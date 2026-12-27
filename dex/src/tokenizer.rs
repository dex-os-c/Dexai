use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

const TOKENIZER_FORMAT: &str = "dex-bpe-v1";

#[derive(Clone, Copy, PartialEq, Eq)]
enum CharKind {
    Space,
    Underscore,
    Word,
    Number,
    Punct,
}

fn is_indic_or_combining_mark(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x0300..=0x036F
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x0981..=0x0983
            | 0x09BC
            | 0x09BE..=0x09CD
            | 0x09D7
            | 0x09E2..=0x09E3
            | 0x0A01..=0x0A03
            | 0x0A3C
            | 0x0A3E..=0x0A4D
            | 0x0A51
            | 0x0A70..=0x0A71
            | 0x0A75
            | 0x0A81..=0x0A83
            | 0x0ABC
            | 0x0ABE..=0x0ACD
            | 0x0AE2..=0x0AE3
            | 0x0B01..=0x0B03
            | 0x0B3C
            | 0x0B3E..=0x0B4D
            | 0x0B55..=0x0B57
            | 0x0B62..=0x0B63
            | 0x0B82
            | 0x0BBE..=0x0BCD
            | 0x0BD7
            | 0x0C00..=0x0C04
            | 0x0C3C
            | 0x0C3E..=0x0C4D
            | 0x0C55..=0x0C56
            | 0x0C62..=0x0C63
            | 0x0C81..=0x0C83
            | 0x0CBC
            | 0x0CBE..=0x0CCD
            | 0x0CD5..=0x0CD6
            | 0x0CE2..=0x0CE3
            | 0x0D00..=0x0D03
            | 0x0D3B..=0x0D3C
            | 0x0D3E..=0x0D4D
            | 0x0D57
            | 0x0D62..=0x0D63
            | 0x200C..=0x200D
    )
}

fn char_kind(c: char) -> CharKind {
    if c.is_whitespace() {
        CharKind::Space
    } else if c == '_' {
        CharKind::Underscore
    } else if c.is_alphabetic() || is_indic_or_combining_mark(c) {
        CharKind::Word
    } else if c.is_numeric() {
        CharKind::Number
    } else {
        CharKind::Punct
    }
}

pub fn pretokenize(text: &str) -> Vec<&str> {
    let items: Vec<(usize, char, CharKind)> = text
        .char_indices()
        .map(|(idx, ch)| (idx, ch, char_kind(ch)))
        .collect();
    let n = items.len();
    let mut chunks = Vec::new();
    let mut i = 0usize;

    while i < n {
        if items[i].1 == ' ' && i + 1 < n && items[i + 1].2 != CharKind::Space {
            let start = items[i].0;
            let target = items[i + 1].2;
            i += 2;
            while i < n && items[i].2 == target {
                i += 1;
            }
            let end = if i < n { items[i].0 } else { text.len() };
            chunks.push(&text[start..end]);
            continue;
        }

        let start = items[i].0;
        let kind = items[i].2;
        i += 1;
        while i < n && items[i].2 == kind {
            i += 1;
        }
        if kind == CharKind::Space && i - 1 > 0 && items[i - 1].0 > start && i < n && items[i - 1].1 == ' ' {
            i -= 1;
        }
        let end = if i < n { items[i].0 } else { text.len() };
        chunks.push(&text[start..end]);
    }

    chunks
}

fn merge_ids(seq: &[u32], pair: (u32, u32), new_id: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(seq.len());
    let mut i = 0usize;
    while i < seq.len() {
        if i + 1 < seq.len() && seq[i] == pair.0 && seq[i + 1] == pair.1 {
            out.push(new_id);
            i += 2;
        } else {
            out.push(seq[i]);
            i += 1;
        }
    }
    out
}

pub struct BpeTokenizer {
    merges: HashMap<(u32, u32), u32>,
    vocab: Vec<Vec<u8>>,
    special_to_id: HashMap<String, u32>,
    id_to_special: HashMap<u32, String>,
    vocab_size: usize,
}

impl BpeTokenizer {
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let raw = fs::read_to_string(path)?;
        let format = extract_json_string(&raw, "format")
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing tokenizer format"))?;
        if format != TOKENIZER_FORMAT {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported tokenizer format: {format}"),
            ));
        }

        let mut vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
        let mut merges = HashMap::new();
        let mut merge_entries = parse_merges_array(&raw)?;
        merge_entries.sort_by_key(|entry| entry.2);
        for (a, b, new_id) in merge_entries {
            if new_id as usize != vocab.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("non-contiguous merge id {new_id}, expected {}", vocab.len()),
                ));
            }
            if a >= new_id || b >= new_id {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid merge ({a}, {b}) -> {new_id}"),
                ));
            }
            let mut combined = Vec::with_capacity(vocab[a as usize].len() + vocab[b as usize].len());
            combined.extend_from_slice(&vocab[a as usize]);
            combined.extend_from_slice(&vocab[b as usize]);
            vocab.push(combined);
            merges.insert((a, b), new_id);
        }

        let mut special_to_id = HashMap::new();
        let mut id_to_special = HashMap::new();
        let mut max_special_end = vocab.len();
        for (id, name) in parse_specials_array(&raw)? {
            if (id as usize) + 1 > max_special_end {
                max_special_end = (id as usize) + 1;
            }
            special_to_id.insert(name.clone(), id);
            id_to_special.insert(id, name);
        }

        let vocab_size = max_special_end.max(vocab.len() + id_to_special.len());
        Ok(Self {
            merges,
            vocab,
            special_to_id,
            id_to_special,
            vocab_size,
        })
    }

    fn split_specials<'a>(&self, text: &'a str) -> Vec<(bool, &'a str)> {
        if self.special_to_id.is_empty() || text.is_empty() {
            return if text.is_empty() {
                Vec::new()
            } else {
                vec![(false, text)]
            };
        }
        let mut specials: Vec<&str> = self.special_to_id.keys().map(String::as_str).collect();
        specials.sort_by(|a, b| b.len().cmp(&a.len()));
        let mut out = Vec::new();
        let mut cursor = 0usize;
        while cursor < text.len() {
            let mut next_hit: Option<(usize, &str)> = None;
            for &sp in &specials {
                if let Some(rel) = text[cursor..].find(sp) {
                    let abs = cursor + rel;
                    match next_hit {
                        None => next_hit = Some((abs, sp)),
                        Some((best, best_sp)) => {
                            if abs < best || (abs == best && sp.len() > best_sp.len()) {
                                next_hit = Some((abs, sp));
                            }
                        }
                    }
                }
            }
            if let Some((pos, sp)) = next_hit {
                if pos > cursor {
                    out.push((false, &text[cursor..pos]));
                }
                out.push((true, &text[pos..pos + sp.len()]));
                cursor = pos + sp.len();
            } else {
                out.push((false, &text[cursor..]));
                break;
            }
        }
        out
    }

    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_bos {
            if let Some(&id) = self.special_to_id.get("<BOS>") {
                ids.push(id);
            }
        }
        for (is_special, seg) in self.split_specials(text) {
            if is_special {
                ids.push(self.special_to_id[seg]);
            } else {
                for chunk in pretokenize(seg) {
                    ids.extend(self.encode_chunk(chunk.as_bytes()));
                }
            }
        }
        if add_eos {
            if let Some(&id) = self.special_to_id.get("<EOS>") {
                ids.push(id);
            }
        }
        ids
    }

    fn encode_chunk(&self, bytes: &[u8]) -> Vec<u32> {
        let mut tokens: Vec<u32> = bytes.iter().map(|&b| b as u32).collect();
        while tokens.len() >= 2 {
            let mut best_pair: Option<(u32, u32)> = None;
            let mut best_rank = u32::MAX;
            for i in 0..tokens.len() - 1 {
                let pair = (tokens[i], tokens[i + 1]);
                if let Some(&rank) = self.merges.get(&pair) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some(pair);
                    }
                }
            }
            let Some(pair) = best_pair else {
                break;
            };
            tokens = merge_ids(&tokens, pair, best_rank);
        }
        tokens
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            if let Some(name) = self.id_to_special.get(&id) {
                if !skip_special_tokens {
                    raw.extend_from_slice(name.as_bytes());
                }
                continue;
            }
            if let Some(bytes) = self.vocab.get(id as usize) {
                raw.extend_from_slice(bytes);
            } else {
                panic!("token ID {id} out of range for vocab_size={}", self.vocab_size);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    pub fn encode_file_to_u32(
        &self,
        src: &Path,
        dst: &Path,
        add_bos: bool,
        add_eos: bool,
    ) -> io::Result<u64> {
        if let Some(parent) = dst.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let fin = BufReader::new(File::open(src)?);
        let mut fout = BufWriter::new(File::create(dst)?);
        let mut line = String::new();
        let mut total = 0u64;
        let mut reader = fin;
        loop {
            line.clear();
            let read = reader.read_line(&mut line)?;
            if read == 0 {
                break;
            }
            let ids = self.encode(&line, add_bos, add_eos);
            total += ids.len() as u64;
            for id in ids {
                fout.write_all(&id.to_le_bytes())?;
            }
        }
        fout.flush()?;
        Ok(total)
    }
}

fn find_key_value_start(raw: &str, key: &str) -> Option<usize> {
    let needle = format!("\"{key}\"");
    let pos = raw.find(&needle)?;
    let rest = &raw[pos + needle.len()..];
    let colon = rest.find(':')?;
    let mut idx = pos + needle.len() + colon + 1;
    let bytes = raw.as_bytes();
    while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
        idx += 1;
    }
    Some(idx)
}

fn parse_json_string_at(bytes: &[u8], start: usize) -> io::Result<(String, usize)> {
    if start >= bytes.len() || bytes[start] != b'"' {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "expected JSON string"));
    }
    let mut out = String::new();
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return Ok((out, i + 1));
        }
        if b == b'\\' {
            i += 1;
            if i >= bytes.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "unterminated escape"));
            }
            match bytes[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'u' => {
                    if i + 4 >= bytes.len() {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad unicode escape"));
                    }
                    let hex = std::str::from_utf8(&bytes[i + 1..i + 5])
                        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad utf8 escape"))?;
                    let code = u32::from_str_radix(hex, 16)
                        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad hex escape"))?;
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                    }
                    i += 4;
                }
                other => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("unknown escape byte {other}"),
                    ));
                }
            }
            i += 1;
        } else {
            let s = std::str::from_utf8(&bytes[i..])
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid utf8"))?;
            let ch = s.chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Err(io::Error::new(io::ErrorKind::InvalidData, "unterminated JSON string"))
}

fn extract_json_string(raw: &str, key: &str) -> Option<String> {
    let start = find_key_value_start(raw, key)?;
    parse_json_string_at(raw.as_bytes(), start).ok().map(|(s, _)| s)
}

fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn parse_u32_at(bytes: &[u8], start: usize) -> io::Result<(u32, usize)> {
    let mut i = start;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == start {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "expected u32"));
    }
    let s = std::str::from_utf8(&bytes[start..i]).unwrap();
    let val = s
        .parse::<u32>()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid u32"))?;
    Ok((val, i))
}

fn parse_merges_array(raw: &str) -> io::Result<Vec<(u32, u32, u32)>> {
    let start = find_key_value_start(raw, "merges")
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing merges array"))?;
    let bytes = raw.as_bytes();
    let mut i = skip_ws(bytes, start);
    if i >= bytes.len() || bytes[i] != b'[' {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "expected [ for merges"));
    }
    i = skip_ws(bytes, i + 1);
    let mut out = Vec::new();
    while i < bytes.len() && bytes[i] != b']' {
        if bytes[i] != b'[' {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "expected [ for merge entry"));
        }
        i = skip_ws(bytes, i + 1);
        let (a, next) = parse_u32_at(bytes, i)?;
        i = skip_ws(bytes, next);
        if bytes.get(i) != Some(&b',') {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "expected , in merge entry"));
        }
        i = skip_ws(bytes, i + 1);
        let (b, next) = parse_u32_at(bytes, i)?;
        i = skip_ws(bytes, next);
        if bytes.get(i) != Some(&b',') {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "expected , in merge entry"));
        }
        i = skip_ws(bytes, i + 1);
        let (new_id, next) = parse_u32_at(bytes, i)?;
        i = skip_ws(bytes, next);
        if bytes.get(i) != Some(&b']') {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "expected ] in merge entry"));
        }
        out.push((a, b, new_id));
        i = skip_ws(bytes, i + 1);
        if bytes.get(i) == Some(&b',') {
            i = skip_ws(bytes, i + 1);
        }
    }
    Ok(out)
}

fn parse_specials_array(raw: &str) -> io::Result<Vec<(u32, String)>> {
    let Some(start) = find_key_value_start(raw, "special_tokens") else {
        return Ok(Vec::new());
    };
    let bytes = raw.as_bytes();
    let mut i = skip_ws(bytes, start);
    if i >= bytes.len() || bytes[i] != b'[' {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "expected [ for special_tokens"));
    }
    i = skip_ws(bytes, i + 1);
    let mut out = Vec::new();
    while i < bytes.len() && bytes[i] != b']' {
        if bytes[i] != b'[' {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "expected [ for special entry"));
        }
        i = skip_ws(bytes, i + 1);
        let (id, next) = parse_u32_at(bytes, i)?;
        i = skip_ws(bytes, next);
        if bytes.get(i) != Some(&b',') {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "expected , in special entry"));
        }
        i = skip_ws(bytes, i + 1);
        let (name, next) = parse_json_string_at(bytes, i)?;
        i = skip_ws(bytes, next);
        if bytes.get(i) != Some(&b']') {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "expected ] in special entry"));
        }
        out.push((id, name));
        i = skip_ws(bytes, i + 1);
        if bytes.get(i) == Some(&b',') {
            i = skip_ws(bytes, i + 1);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pretokenize_indic_lossless() {
        let tamil = "தமிழ் மொழி";
        let ta_chunks = pretokenize(tamil);
        assert_eq!(ta_chunks, vec!["தமிழ்", " மொழி"]);
        assert_eq!(ta_chunks.concat(), tamil);

        let hindi = "नमस्ते दुनिया";
        let hi_chunks = pretokenize(hindi);
        assert_eq!(hi_chunks, vec!["नमस्ते", " दुनिया"]);
        assert_eq!(hi_chunks.concat(), hindi);

        let mixed = "Hello, தமிழ் & हिंदी! 2026\n\n  ok";
        assert_eq!(pretokenize(mixed).concat(), mixed);
    }

    #[test]
    fn test_load_and_roundtrip() {
        let json = r#"{
  "format": "dex-bpe-v1",
  "vocab_size": 260,
  "special_tokens": [[257, "<PAD>"], [258, "<BOS>"], [259, "<EOS>"]],
  "merges": [[97, 116, 256]]
}"#;
        let path = std::env::temp_dir().join(format!("dex_tok_test_{}.json", std::process::id()));
        fs::write(&path, json).unwrap();
        let tok = BpeTokenizer::load(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(tok.vocab_size(), 260);
        let sample = "cat தமிழ் மொழி नमस्ते दुनिया! 🔥\n";
        let ids = tok.encode(sample, true, true);
        assert_eq!(tok.decode(&ids, true), sample);

        let with_eos = "Once upon a time.<EOS>\nNext story.<EOS>\n";
        let eos_ids = tok.encode(with_eos, false, false);
        assert_eq!(eos_ids.iter().filter(|&&id| id == 259).count(), 2);
        assert_eq!(tok.decode(&eos_ids, false), with_eos);
    }
}

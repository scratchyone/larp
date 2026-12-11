//! The little JSON the ledger reads and writes: the achievements service's
//! update body, the ledger's own snapshot and the names file. Objects keep
//! their keys in order; numbers are `f64`.

use std::fmt::Write as _;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Value {
    Null,
    Bool(bool),
    Number(f64),
    Text(String),
    List(Vec<Value>),
    Object(Vec<(String, Value)>),
}

impl Value {
    pub(crate) fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub(crate) fn text(&self) -> Option<&str> {
        match self {
            Value::Text(t) => Some(t),
            _ => None,
        }
    }

    pub(crate) fn number(&self) -> Option<f64> {
        match self {
            Value::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub(crate) fn boolean(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub(crate) fn list(&self) -> Option<&[Value]> {
        match self {
            Value::List(items) => Some(items),
            _ => None,
        }
    }

    /// A text, or a whole number written as one (`"12"` or `12`).
    pub(crate) fn id(&self) -> Option<String> {
        match self {
            Value::Text(t) if !t.trim().is_empty() => Some(t.trim().to_owned()),
            Value::Number(n) if n.fract() == 0.0 && *n >= 0.0 => Some(format!("{n:.0}")),
            _ => None,
        }
    }
}

/// `text` parsed, or none if it is not one JSON value (with nothing after it
/// but whitespace).
pub(crate) fn parse(text: &str) -> Option<Value> {
    let mut p = Parser {
        s: text.as_bytes(),
        at: 0,
        depth: 0,
    };
    let v = p.value()?;
    p.space();
    (p.at == p.s.len()).then_some(v)
}

struct Parser<'a> {
    s: &'a [u8],
    at: usize,
    depth: u32,
}

/// Deeper than this is not a file of ours.
const MAX_DEPTH: u32 = 64;

impl Parser<'_> {
    fn space(&mut self) {
        while self.s.get(self.at).is_some_and(|c| c.is_ascii_whitespace()) {
            self.at += 1;
        }
    }

    fn eat(&mut self, word: &[u8]) -> bool {
        if self.s[self.at..].starts_with(word) {
            self.at += word.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self) -> Option<Value> {
        self.space();
        match *self.s.get(self.at)? {
            b'{' => self.nested(|p| p.object()),
            b'[' => self.nested(|p| p.list()),
            b'"' => self.string().map(Value::Text),
            b't' => self.eat(b"true").then_some(Value::Bool(true)),
            b'f' => self.eat(b"false").then_some(Value::Bool(false)),
            b'n' => self.eat(b"null").then_some(Value::Null),
            _ => self.number(),
        }
    }

    fn nested(&mut self, f: impl FnOnce(&mut Self) -> Option<Value>) -> Option<Value> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return None;
        }
        let v = f(self);
        self.depth -= 1;
        v
    }

    fn object(&mut self) -> Option<Value> {
        self.at += 1;
        let mut fields = Vec::new();
        self.space();
        if self.eat(b"}") {
            return Some(Value::Object(fields));
        }
        loop {
            self.space();
            if self.s.get(self.at) != Some(&b'"') {
                return None;
            }
            let key = self.string()?;
            self.space();
            if !self.eat(b":") {
                return None;
            }
            fields.push((key, self.value()?));
            self.space();
            if self.eat(b",") {
                continue;
            }
            return self.eat(b"}").then_some(Value::Object(fields));
        }
    }

    fn list(&mut self) -> Option<Value> {
        self.at += 1;
        let mut items = Vec::new();
        self.space();
        if self.eat(b"]") {
            return Some(Value::List(items));
        }
        loop {
            items.push(self.value()?);
            self.space();
            if self.eat(b",") {
                continue;
            }
            return self.eat(b"]").then_some(Value::List(items));
        }
    }

    fn number(&mut self) -> Option<Value> {
        let start = self.at;
        while self
            .s
            .get(self.at)
            .is_some_and(|c| matches!(c, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'))
        {
            self.at += 1;
        }
        let text = std::str::from_utf8(&self.s[start..self.at]).ok()?;
        text.parse::<f64>()
            .ok()
            .filter(|n| n.is_finite())
            .map(Value::Number)
    }

    fn hex4(&mut self) -> Option<u32> {
        let digits = self.s.get(self.at..self.at + 4)?;
        let n = u32::from_str_radix(std::str::from_utf8(digits).ok()?, 16).ok()?;
        self.at += 4;
        Some(n)
    }

    fn string(&mut self) -> Option<String> {
        self.at += 1;
        let mut out = Vec::new();
        loop {
            let c = *self.s.get(self.at)?;
            self.at += 1;
            match c {
                b'"' => return String::from_utf8(out).ok(),
                b'\\' => {
                    let e = *self.s.get(self.at)?;
                    self.at += 1;
                    let ch = match e {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let hi = self.hex4()?;
                            let code = if (0xD800..0xDC00).contains(&hi) {
                                if !self.eat(b"\\u") {
                                    return None;
                                }
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return None;
                                }
                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                            } else {
                                hi
                            };
                            char::from_u32(code)?
                        }
                        _ => return None,
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                c if c < 0x20 => return None,
                c => out.push(c),
            }
        }
    }
}

/// `text` as a JSON string, quotes included.
pub(crate) fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_services_update_body() {
        let body = r#"{"action":"progressUpdate","serviceConfigId":"00000000-0000-0000-0000-00007952987a","titleId":2035456122,"userId":"2533274792693551","achievements":[{"id":"12","percentComplete":100}]}"#;
        let v = parse(body).unwrap();
        assert_eq!(
            v.get("action").and_then(Value::text),
            Some("progressUpdate")
        );
        assert_eq!(
            v.get("titleId").and_then(Value::number),
            Some(f64::from(0x7952_987A_u32))
        );
        let a = &v.get("achievements").and_then(Value::list).unwrap()[0];
        assert_eq!(a.get("id").and_then(Value::id).as_deref(), Some("12"));
        assert_eq!(
            a.get("percentComplete").and_then(Value::number),
            Some(100.0)
        );
    }

    #[test]
    fn strings_round_trip_through_quote() {
        let tricky = "Tab\there \"quoted\" back\\slash é 🎉 \u{1}";
        assert_eq!(parse(&quote(tricky)), Some(Value::Text(tricky.to_owned())));
        assert_eq!(
            parse(r#""\ud83c\udf89""#),
            Some(Value::Text("🎉".to_owned()))
        );
    }

    #[test]
    fn rejects_what_is_not_one_value() {
        for bad in [
            "",
            "{",
            "[1,",
            r#"{"a" 1}"#,
            "{} {}",
            "tru",
            r#""\ud83c""#,
            "NaN",
            "\"a\nb\"",
        ] {
            assert_eq!(parse(bad), None, "{bad:?}");
        }
        let deep = "[".repeat(200) + &"]".repeat(200);
        assert_eq!(parse(&deep), None);
    }
}

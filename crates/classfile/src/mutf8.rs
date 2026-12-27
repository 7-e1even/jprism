use std::borrow::Cow;
use std::fmt;

/// Zero-copy wrapper over JVM Modified UTF-8 bytes (JVMS §4.4.7).
///
/// Pure ASCII strings without embedded NUL decode with zero allocations.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Mutf8Str<'a>(&'a [u8]);

impl<'a> Mutf8Str<'a> {
    #[inline]
    pub const fn from_bytes(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.0
    }

    /// Decode to a `Cow<'a, str>` using a zero-copy fast path for plain ASCII.
    pub fn decode(&self) -> Cow<'a, str> {
        if self.0.iter().all(|&b| (0x01..=0x7F).contains(&b)) {
            // SAFETY: every byte is in 0x01..=0x7F, which is guaranteed valid UTF-8.
            let s = unsafe { std::str::from_utf8_unchecked(self.0) };
            return Cow::Borrowed(s);
        }
        Cow::Owned(decode_mutf8_slow(self.0))
    }
}

impl fmt::Debug for Mutf8Str<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.decode(), f)
    }
}

impl fmt::Display for Mutf8Str<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.decode())
    }
}

/// Decodes JVM Modified UTF-8 (including `0xC0 0x80` NUL and CESU-8 surrogate pairs)
/// into UTF-8 `String`, replacing malformed or lone surrogates with U+FFFD.
fn decode_mutf8_slow(bytes: &[u8]) -> String {
    let mut utf16 = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let b0 = bytes[i];
        if b0 < 0x80 {
            utf16.push(b0 as u16);
            i += 1;
        } else if (b0 & 0xE0) == 0xC0 && i + 1 < bytes.len() {
            let b1 = bytes[i + 1];
            let ch = (((b0 & 0x1F) as u16) << 6) | ((b1 & 0x3F) as u16);
            utf16.push(ch);
            i += 2;
        } else if (b0 & 0xF0) == 0xE0 && i + 2 < bytes.len() {
            let b1 = bytes[i + 1];
            let b2 = bytes[i + 2];
            let ch = (((b0 & 0x0F) as u16) << 12)
                | (((b1 & 0x3F) as u16) << 6)
                | ((b2 & 0x3F) as u16);
            utf16.push(ch);
            i += 3;
        } else {
            utf16.push(0xFFFD);
            i += 1;
        }
    }
    String::from_utf16_lossy(&utf16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_is_borrowed() {
        let m = Mutf8Str::from_bytes(b"java/lang/Object");
        let decoded = m.decode();
        assert!(matches!(decoded, Cow::Borrowed("java/lang/Object")));
    }

    #[test]
    fn decodes_embedded_nul_and_surrogate_pair() {
        // "a\0" + U+1F600 (😀 = D83D DE00 in MUTF-8: ED A0 BD ED B8 80)
        let bytes = [b'a', 0xC0, 0x80, 0xED, 0xA0, 0xBD, 0xED, 0xB8, 0x80];
        let decoded = Mutf8Str::from_bytes(&bytes).decode();
        assert_eq!(decoded, "a\0😀");
    }
}

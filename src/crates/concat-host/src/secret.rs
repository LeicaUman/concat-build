// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah

//! A key at rest: the bytes encrypted for this user, on this machine.
//!
//! An API key is a password that happens to be long. Writing it into a
//! settings file in the clear means every other program on the machine - and
//! every backup of that folder - reads it, so what the file holds is what
//! Windows' DPAPI made of it: bytes only the user who wrote them can open,
//! which no other account, no other machine and no copy of the file can.
//!
//! What this is not: protection from the user's own programs while they are
//! logged in. DPAPI protects the file at rest, which is the threat a settings
//! file has.
//!
//! Elsewhere there is no such thing to call (the Mac has the Keychain, and
//! this build has no binding to it), so the text is held as it was given.
//! [`encrypts`] says which of the two happened, and the settings page says so.

/// Whether the text [`protect`] returns is unreadable without this user.
///
/// True on Windows; false elsewhere, where [`protect`] holds the text as it
/// was given and the settings page tells the user so.
pub const fn encrypts() -> bool {
    cfg!(target_os = "windows")
}

/// `plain` as it should be written down: base64 of this user's DPAPI bytes on
/// Windows, `plain` itself elsewhere.
pub fn protect(plain: &str) -> Result<String, String> {
    #[cfg(target_os = "windows")]
    {
        let protected = windows::protect(plain.as_bytes())?;
        Ok(encode(&protected))
    }
    #[cfg(not(target_os = "windows"))]
    {
        Ok(plain.to_owned())
    }
}

/// The text behind [`protect`], or why it could not be read - a key written
/// by another Windows account says so rather than being taken as garbage.
pub fn unprotect(protected: &str) -> Result<String, String> {
    #[cfg(target_os = "windows")]
    {
        let bytes = decode(protected)?;
        let plain = windows::unprotect(&bytes)?;
        String::from_utf8(plain).map_err(|_| "the key is not text".to_owned())
    }
    #[cfg(not(target_os = "windows"))]
    {
        Ok(protected.to_owned())
    }
}

/// `bytes` as text that can live in JSON.
#[cfg(target_os = "windows")]
fn encode(bytes: &[u8]) -> String {
    use base64::engine::general_purpose::STANDARD;
    use base64::Engine as _;
    STANDARD.encode(bytes)
}

/// The bytes [`encode`] wrote.
#[cfg(target_os = "windows")]
fn decode(text: &str) -> Result<Vec<u8>, String> {
    use base64::engine::general_purpose::STANDARD;
    use base64::Engine as _;
    STANDARD
        .decode(text.trim())
        .map_err(|_| "the saved key is not readable - enter it again".to_owned())
}

/// DPAPI itself, which is only Windows'.
#[cfg(target_os = "windows")]
mod windows {
    use std::ptr;

    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CryptProtectData, CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };

    /// What the system makes of `plain`: bytes only this user can open.
    pub(super) fn protect(plain: &[u8]) -> Result<Vec<u8>, String> {
        let mut input = plain.to_vec();
        let mut pinned = CRYPT_INTEGER_BLOB {
            cbData: input.len() as u32,
            pbData: input.as_mut_ptr(),
        };
        let mut out = CRYPT_INTEGER_BLOB {
            cbData: 0,
            pbData: ptr::null_mut(),
        };
        // SAFETY: both blobs describe live buffers for the whole call, and the
        // descriptor, entropy, reserved and prompt arguments are the nulls the
        // API documents as "none". The output blob is the system's to allocate
        // and ours to free, which `take` does.
        let ok = unsafe {
            CryptProtectData(
                &mut pinned,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out,
            )
        };
        if ok == 0 {
            return Err("the system would not encrypt the key".to_owned());
        }
        Ok(unsafe { take(out) })
    }

    /// The text behind bytes `protect` made.
    pub(super) fn unprotect(protected: &[u8]) -> Result<Vec<u8>, String> {
        let mut input = protected.to_vec();
        let mut pinned = CRYPT_INTEGER_BLOB {
            cbData: input.len() as u32,
            pbData: input.as_mut_ptr(),
        };
        let mut out = CRYPT_INTEGER_BLOB {
            cbData: 0,
            pbData: ptr::null_mut(),
        };
        // SAFETY: as in `protect`; the description pointer is one the API is
        // allowed to fill with null, which is what is passed for it.
        let ok = unsafe {
            CryptUnprotectData(
                &mut pinned,
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out,
            )
        };
        if ok == 0 {
            return Err("the saved key cannot be read here - enter it again".to_owned());
        }
        Ok(unsafe { take(out) })
    }

    /// The system-allocated `blob` copied into a `Vec`, and freed.
    ///
    /// # Safety
    ///
    /// `blob` must be one DPAPI just filled in: a pointer to `cbData` bytes
    /// owned by the process heap, not yet freed.
    unsafe fn take(blob: CRYPT_INTEGER_BLOB) -> Vec<u8> {
        if blob.pbData.is_null() || blob.cbData == 0 {
            return Vec::new();
        }
        let bytes = unsafe { std::slice::from_raw_parts(blob.pbData, blob.cbData as usize) };
        let copied = bytes.to_vec();
        unsafe {
            LocalFree(blob.pbData.cast());
        }
        copied
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_survives_a_round_trip() {
        let key = "sk-0123456789abcdef0123456789abcdef";
        let at_rest = protect(key).expect("protected");
        let back = unprotect(&at_rest).expect("unprotected");
        assert_eq!(back, key);
    }

    #[test]
    fn what_is_written_down_is_not_the_key_itself() {
        if !encrypts() {
            return;
        }
        let key = "sk-0123456789abcdef0123456789abcdef";
        let at_rest = protect(key).expect("protected");
        assert!(!at_rest.contains("0123456789abcdef"));
    }

    #[test]
    fn rubbish_is_refused_rather_than_taken_as_a_key() {
        if !encrypts() {
            return;
        }
        assert!(unprotect("not base64 at all!!").is_err());
    }
}

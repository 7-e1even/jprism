use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct ClassFlags(pub u16);

impl ClassFlags {
    pub const PUBLIC: u16 = 0x0001;
    pub const FINAL: u16 = 0x0010;
    pub const SUPER: u16 = 0x0020;
    pub const INTERFACE: u16 = 0x0200;
    pub const ABSTRACT: u16 = 0x0400;
    pub const SYNTHETIC: u16 = 0x1000;
    pub const ANNOTATION: u16 = 0x2000;
    pub const ENUM: u16 = 0x4000;
    pub const MODULE: u16 = 0x8000;

    #[inline]
    pub const fn contains(self, mask: u16) -> bool {
        (self.0 & mask) != 0
    }

    pub fn names(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.contains(Self::PUBLIC) {
            out.push("public");
        }
        if self.contains(Self::FINAL) {
            out.push("final");
        }
        if self.contains(Self::ABSTRACT) && !self.contains(Self::INTERFACE) {
            out.push("abstract");
        }
        if self.contains(Self::SYNTHETIC) {
            out.push("synthetic");
        }
        if self.contains(Self::ANNOTATION) {
            out.push("@interface");
        } else if self.contains(Self::INTERFACE) {
            out.push("interface");
        } else if self.contains(Self::ENUM) {
            out.push("enum");
        } else if self.contains(Self::MODULE) {
            out.push("module");
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct FieldFlags(pub u16);

impl FieldFlags {
    pub const PUBLIC: u16 = 0x0001;
    pub const PRIVATE: u16 = 0x0002;
    pub const PROTECTED: u16 = 0x0004;
    pub const STATIC: u16 = 0x0008;
    pub const FINAL: u16 = 0x0010;
    pub const VOLATILE: u16 = 0x0040;
    pub const TRANSIENT: u16 = 0x0080;
    pub const SYNTHETIC: u16 = 0x1000;
    pub const ENUM: u16 = 0x4000;

    #[inline]
    pub const fn contains(self, mask: u16) -> bool {
        (self.0 & mask) != 0
    }

    pub fn names(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.contains(Self::PUBLIC) {
            out.push("public");
        }
        if self.contains(Self::PRIVATE) {
            out.push("private");
        }
        if self.contains(Self::PROTECTED) {
            out.push("protected");
        }
        if self.contains(Self::STATIC) {
            out.push("static");
        }
        if self.contains(Self::FINAL) {
            out.push("final");
        }
        if self.contains(Self::VOLATILE) {
            out.push("volatile");
        }
        if self.contains(Self::TRANSIENT) {
            out.push("transient");
        }
        if self.contains(Self::SYNTHETIC) {
            out.push("synthetic");
        }
        if self.contains(Self::ENUM) {
            out.push("enum");
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct MethodFlags(pub u16);

impl MethodFlags {
    pub const PUBLIC: u16 = 0x0001;
    pub const PRIVATE: u16 = 0x0002;
    pub const PROTECTED: u16 = 0x0004;
    pub const STATIC: u16 = 0x0008;
    pub const FINAL: u16 = 0x0010;
    pub const SYNCHRONIZED: u16 = 0x0020;
    pub const BRIDGE: u16 = 0x0040;
    pub const VARARGS: u16 = 0x0080;
    pub const NATIVE: u16 = 0x0100;
    pub const ABSTRACT: u16 = 0x0400;
    pub const STRICT: u16 = 0x0800;
    pub const SYNTHETIC: u16 = 0x1000;

    #[inline]
    pub const fn contains(self, mask: u16) -> bool {
        (self.0 & mask) != 0
    }

    pub fn names(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.contains(Self::PUBLIC) {
            out.push("public");
        }
        if self.contains(Self::PRIVATE) {
            out.push("private");
        }
        if self.contains(Self::PROTECTED) {
            out.push("protected");
        }
        if self.contains(Self::STATIC) {
            out.push("static");
        }
        if self.contains(Self::FINAL) {
            out.push("final");
        }
        if self.contains(Self::SYNCHRONIZED) {
            out.push("synchronized");
        }
        if self.contains(Self::NATIVE) {
            out.push("native");
        }
        if self.contains(Self::ABSTRACT) {
            out.push("abstract");
        }
        if self.contains(Self::BRIDGE) {
            out.push("bridge");
        }
        if self.contains(Self::SYNTHETIC) {
            out.push("synthetic");
        }
        out
    }
}

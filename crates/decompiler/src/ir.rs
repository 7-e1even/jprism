//! Arena-backed Index-based SSA IR with `u32` handles and closed enums (zero `Rc`/`RefCell`).

use std::collections::BTreeMap;

use crate::descriptor::JType;

macro_rules! define_id {
    ($name:ident) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub u32);

        impl $name {
            #[inline]
            pub const fn index(self) -> usize {
                self.0 as usize
            }
        }
    };
}

define_id!(ValueId);
define_id!(StmtId);
define_id!(BlockId);
define_id!(RegionId);
define_id!(VarId);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
    BitNot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Shl,
    Shr,
    Ushr,
    BitAnd,
    BitOr,
    BitXor,
    /// `lcmp`: returns -1, 0, or 1
    LCmp,
    /// `fcmpl` / `dcmpl`: returns -1 on NaN
    CmpL,
    /// `fcmpg` / `dcmpg`: returns +1 on NaN
    CmpG,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    LogAnd,
    LogOr,
}

impl BinOp {
    pub fn is_comparison(self) -> bool {
        matches!(
            self,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        )
    }

    pub fn is_boolean_result(self) -> bool {
        self.is_comparison() || matches!(self, BinOp::LogAnd | BinOp::LogOr)
    }

    pub fn negate_ordered(self) -> Option<Self> {
        match self {
            BinOp::Eq => Some(BinOp::Ne),
            BinOp::Ne => Some(BinOp::Eq),
            BinOp::Lt => Some(BinOp::Ge),
            BinOp::Le => Some(BinOp::Gt),
            BinOp::Gt => Some(BinOp::Le),
            BinOp::Ge => Some(BinOp::Lt),
            _ => None,
        }
    }

    pub fn swap_operands(self) -> Option<Self> {
        match self {
            BinOp::Eq => Some(BinOp::Eq),
            BinOp::Ne => Some(BinOp::Ne),
            BinOp::Lt => Some(BinOp::Gt),
            BinOp::Le => Some(BinOp::Ge),
            BinOp::Gt => Some(BinOp::Lt),
            BinOp::Ge => Some(BinOp::Le),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvokeKind {
    Virtual,
    Special,
    Static,
    Interface,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    Null,
    Bool(bool),
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    String(String),
    Class(JType),
}

#[derive(Debug, Clone)]
pub enum ResolvedIndy {
    /// Java 9+ `StringConcatFactory.makeConcatWithConstants` / `makeConcat`
    StringConcat {
        /// Ordered parts: either a literal text segment or an index into `args`
        parts: Vec<ConcatTemplatePart>,
    },
    /// Java 8+ `LambdaMetafactory.metafactory` / `altMetafactory`
    Lambda {
        interface_method_name: String,
        sam_params: Vec<JType>,
        sam_return: JType,
        impl_kind: u8,
        impl_owner: String,
        impl_name: String,
        impl_descriptor: String,
        is_same_class_synthetic: bool,
        is_serializable: bool,
        marker_interfaces: Vec<String>,
    },
    /// Java 21+ `SwitchBootstraps.typeSwitch` / `enumSwitch` (JEP 441 pattern & null-safe switch)
    TypeSwitch {
        is_enum_switch: bool,
        enum_class: Option<String>,
        labels: Vec<SwitchLabel>,
    },
}

#[derive(Debug, Clone)]
pub enum SwitchLabel {
    String(String),
    Int(i32),
    Class(JType),
    EnumConst(String),
}

#[derive(Debug, Clone)]
pub enum ConcatTemplatePart {
    Literal(String),
    Arg(usize),
}

#[derive(Debug, Clone)]
pub enum ValueOp {
    /// Method parameter (for instance methods, slot 0 is `this`).
    Param {
        slot: u16,
        is_this: bool,
    },
    /// Exception object pushed onto the operand stack on entry to a catch handler.
    CaughtException {
        catch_type: Option<String>,
    },
    /// Compile-time constant literal.
    Const(Literal),
    /// SSA Phi node merging values from predecessor blocks.
    Phi {
        block: BlockId,
        inputs: Vec<(BlockId, ValueId)>,
        slot_hint: Option<u16>,
    },
    /// Reference to a materialized local variable (produced after de-SSA / coalescing, or pre-Mem2Reg).
    Var(VarId),
    /// Temporary pre-Mem2Reg load from a JVM local slot.
    LoadSlot {
        slot: u16,
    },
    Unary {
        op: UnaryOp,
        operand: ValueId,
    },
    Binary {
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// Explicit primitive conversion (`i2l`, `i2b`, ...) or reference `checkcast`.
    Cast {
        operand: ValueId,
        to: JType,
        is_checkcast: bool,
    },
    InstanceOf {
        operand: ValueId,
        ty: JType,
    },
    ArrayLength {
        array: ValueId,
    },
    ArrayLoad {
        array: ValueId,
        index: ValueId,
        elem_type: JType,
    },
    GetStatic {
        owner: String,
        name: String,
        field_type: JType,
    },
    GetField {
        object: ValueId,
        owner: String,
        name: String,
        field_type: JType,
    },
    /// Raw uninitialized allocation (`new`), before `<init>` sugar merges it into `NewObject`.
    New {
        class_name: String,
    },
    /// Combined `new T` + `invokespecial T.<init>(args...)`.
    NewObject {
        class_name: String,
        args: Vec<ValueId>,
        arg_types: Vec<JType>,
    },
    /// `new T[d0][d1]...`
    NewArray {
        elem_type: JType,
        counts: Vec<ValueId>,
    },
    /// Sugared `new T[]{e0, e1, ...}`
    NewArrayInit {
        elem_type: JType,
        elements: Vec<ValueId>,
    },
    Invoke {
        kind: InvokeKind,
        owner: String,
        name: String,
        receiver: Option<ValueId>,
        args: Vec<ValueId>,
        arg_types: Vec<JType>,
        ret_type: JType,
    },
    InvokeDynamic {
        bsm_index: u16,
        name: String,
        args: Vec<ValueId>,
        arg_types: Vec<JType>,
        ret_type: JType,
        resolved: Option<ResolvedIndy>,
    },
    /// Sugared `cond ? then_val : else_val`.
    Ternary {
        cond: ValueId,
        then_val: ValueId,
        else_val: ValueId,
    },
    /// Sugared string concatenation (`a + b + c`).
    StringConcat {
        parts: Vec<ValueId>,
    },
}

#[derive(Debug, Clone)]
pub struct ValueData {
    pub ty: JType,
    pub op: ValueOp,
    /// Optional bytecode offset where this value was created.
    pub pc: Option<u32>,
    /// Optional JVM local variable slot associated with this SSA value (for debug name lookup).
    pub slot_hint: Option<u16>,
    /// If materialized into a Java local variable after de-SSA, points to that `VarId`.
    pub bound_var: Option<VarId>,
}

impl ValueData {
    /// Returns true if evaluating this value has no observable side effects and cannot throw
    /// (excluding pure constants and local variable reads).
    pub fn is_side_effect_free(&self) -> bool {
        matches!(
            self.op,
            ValueOp::Param { .. }
                | ValueOp::CaughtException { .. }
                | ValueOp::Const(_)
                | ValueOp::Phi { .. }
                | ValueOp::Var(_)
                | ValueOp::LoadSlot { .. }
                | ValueOp::Unary { .. }
                | ValueOp::InstanceOf { .. }
                | ValueOp::New { .. }
                | ValueOp::Ternary { .. }
        ) || match &self.op {
            ValueOp::Binary { op, .. } => !matches!(op, BinOp::Div | BinOp::Rem),
            ValueOp::Cast { is_checkcast, .. } => !is_checkcast,
            _ => false,
        }
    }

    /// Returns true if the value can never be reordered across arbitrary writes/calls because
    /// it reads mutable heap/array/field state or performs an effect.
    pub fn reads_heap_or_has_effect(&self) -> bool {
        !self.is_side_effect_free()
    }
}

#[derive(Debug, Clone)]
pub enum Stmt {
    /// Evaluate a value purely for its side effect (e.g., void call, `new Foo()`, or pinned impure value).
    Eval(ValueId),
    /// Pre-Mem2Reg write to a JVM local variable slot.
    StoreSlot {
        slot: u16,
        value: ValueId,
    },
    /// Assignment to a Java local variable (`var = value;`).
    AssignVar {
        var: VarId,
        value: ValueId,
    },
    /// Compound assignment (`var += rhs;` / `var -= rhs;` / etc.).
    CompoundAssign {
        var: VarId,
        op: BinOp,
        rhs: ValueId,
    },
    /// Post/pre increment or decrement (`var++` / `var--`).
    IncDec {
        var: VarId,
        delta: i32,
    },
    /// `Owner.field = value;`
    PutStatic {
        owner: String,
        name: String,
        field_type: JType,
        value: ValueId,
    },
    /// `object.field = value;`
    PutField {
        object: ValueId,
        owner: String,
        name: String,
        field_type: JType,
        value: ValueId,
    },
    /// `array[index] = value;`
    ArrayStore {
        array: ValueId,
        index: ValueId,
        elem_type: JType,
        value: ValueId,
    },
    /// `super(args...)` or `this(args...)` inside a constructor `<init>`.
    SuperOrThisInit {
        is_super: bool,
        args: Vec<ValueId>,
        arg_types: Vec<JType>,
    },
    MonitorEnter(ValueId),
    MonitorExit(ValueId),
    /// Removed/elided statement (keeps `StmtId` indices stable inside the arena).
    Nop,
}

#[derive(Debug, Clone)]
pub struct StmtData {
    pub stmt: Stmt,
    pub pc: Option<u32>,
}

#[derive(Debug, Clone)]
pub enum Terminator {
    Unreachable,
    Goto(BlockId),
    CondBranch {
        cond: ValueId,
        true_bb: BlockId,
        false_bb: BlockId,
    },
    Switch {
        selector: ValueId,
        /// `(case_key, target_block)` pairs
        cases: Vec<(i32, BlockId)>,
        default_bb: BlockId,
    },
    Return(Option<ValueId>),
    Throw(ValueId),
}

impl Terminator {
    pub fn successors(&self) -> Vec<BlockId> {
        match self {
            Terminator::Unreachable | Terminator::Return(_) | Terminator::Throw(_) => Vec::new(),
            Terminator::Goto(t) => vec![*t],
            Terminator::CondBranch {
                true_bb, false_bb, ..
            } => {
                if true_bb == false_bb {
                    vec![*true_bb]
                } else {
                    vec![*true_bb, *false_bb]
                }
            }
            Terminator::Switch {
                cases, default_bb, ..
            } => {
                let mut out = Vec::with_capacity(cases.len() + 1);
                for &(_, b) in cases {
                    if !out.contains(&b) {
                        out.push(b);
                    }
                }
                if !out.contains(default_bb) {
                    out.push(*default_bb);
                }
                out
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub id: BlockId,
    pub start_pc: u32,
    pub end_pc: u32,
    pub preds: Vec<BlockId>,
    pub succs: Vec<BlockId>,
    /// Exception handler blocks reachable if an instruction in this block throws.
    pub ex_succs: Vec<BlockId>,
    /// Blocks in protected try ranges that can transfer to this handler block on exception.
    pub ex_preds: Vec<BlockId>,
    /// True if this block is the entry point of one or more exception handlers.
    pub is_handler_entry: bool,
    /// SSA Phis at entry of this block (both stack-boundary Phis and local-variable Phis).
    pub phis: Vec<ValueId>,
    /// Ordered statements executed in this block.
    pub stmts: Vec<StmtId>,
    /// Edge-copy assignments emitted right before jumping to a specific successor `(succ, stmts)`.
    pub edge_copies: Vec<(BlockId, Vec<StmtId>)>,
    pub terminator: Terminator,
}

#[derive(Debug, Clone)]
pub struct ExceptionHandlerIr {
    pub start_pc: u32,
    pub end_pc: u32,
    pub handler_block: BlockId,
    /// `None` means catch-all (`catch_type == 0`, i.e. `finally` / `synchronized` / `Throwable`).
    pub catch_type: Option<String>,
    /// Protected basic blocks whose `start_pc` falls in `[start_pc, end_pc)`.
    pub try_blocks: Vec<BlockId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarKind {
    This,
    Param,
    Local,
    CatchException,
    Temp,
}

#[derive(Debug, Clone)]
pub struct VarData {
    pub id: VarId,
    pub name: String,
    pub ty: JType,
    pub kind: VarKind,
    pub slot_hint: Option<u16>,
    /// True if this variable was created from a real `LocalVariableTable` name.
    pub has_debug_name: bool,
}

#[derive(Debug, Clone)]
pub enum LoopKind {
    Infinite,
    While {
        cond: ValueId,
    },
    DoWhile {
        cond: ValueId,
    },
    For {
        init: Option<StmtId>,
        cond: ValueId,
        update: Option<StmtId>,
    },
    ForEach {
        elem_var: VarId,
        iterable: ValueId,
        /// Original `Iterator` variable for Iterable `for-each` (None for array `for-each`).
        iter_var: Option<VarId>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SwitchCaseKey {
    Int(i32),
    String(String),
}

#[derive(Debug, Clone)]
pub struct SwitchCaseRegion {
    pub keys: Vec<SwitchCaseKey>,
    pub is_default: bool,
    pub body: RegionId,
}

#[derive(Debug, Clone)]
pub struct CatchRegion {
    pub catch_type: Option<String>,
    pub exception_var: VarId,
    pub body: RegionId,
}

#[derive(Debug, Clone)]
pub enum Region {
    Empty,
    Block {
        stmts: Vec<StmtId>,
    },
    Seq(Vec<RegionId>),
    If {
        cond: ValueId,
        then_region: RegionId,
        else_region: Option<RegionId>,
    },
    Loop {
        label: Option<u32>,
        kind: LoopKind,
        body: RegionId,
    },
    Switch {
        label: Option<u32>,
        selector: ValueId,
        cases: Vec<SwitchCaseRegion>,
    },
    TryCatch {
        try_body: RegionId,
        catches: Vec<CatchRegion>,
        finally_body: Option<RegionId>,
    },
    TryWithResources {
        /// `(res_var, init_expr)` pairs declared inside `try (T r1 = e1; ...) { ... }`.
        resources: Vec<(VarId, ValueId)>,
        try_body: RegionId,
        catches: Vec<CatchRegion>,
        finally_body: Option<RegionId>,
    },
    Synchronized {
        monitor: ValueId,
        body: RegionId,
    },
    LabeledBlock {
        label: u32,
        body: RegionId,
    },
    Break(Option<u32>),
    Continue(Option<u32>),
    Return(Option<ValueId>),
    Throw(ValueId),
}

/// Complete arena-backed IR for a single JVM method.
#[derive(Debug, Clone)]
pub struct MethodIr {
    pub class_name: String,
    pub super_name: Option<String>,
    pub method_name: String,
    pub is_static: bool,
    pub is_constructor: bool,
    pub is_clinit: bool,
    pub param_types: Vec<JType>,
    pub return_type: JType,
    pub max_locals: u16,

    // Flat arenas indexed by u32 handles
    pub values: Vec<ValueData>,
    pub stmts: Vec<StmtData>,
    pub blocks: Vec<BasicBlock>,
    pub regions: Vec<Region>,
    pub vars: Vec<VarData>,

    pub entry: BlockId,
    pub root_region: Option<RegionId>,
    pub param_vars: Vec<VarId>,
    pub this_var: Option<VarId>,
    pub exception_handlers: Vec<ExceptionHandlerIr>,

    /// Debug local variable table entries: `(start_pc, end_pc, slot, name, ty)`
    pub debug_locals: Vec<(u32, u32, u16, String, JType)>,

    /// JVM-verified `StackMapTable` local slot types at frame PCs: `pc -> slot_types`.
    pub stack_map_locals: BTreeMap<u32, Vec<JType>>,

    /// If CFG structuring could not produce a sound structured region (e.g. an irreducible/bailed
    /// constructor), records the fail-closed reason so the emitter produces a stub instead of
    /// silently truncated code.
    pub structure_error: Option<String>,
}

impl MethodIr {
    pub fn new(
        class_name: String,
        super_name: Option<String>,
        method_name: String,
        is_static: bool,
        param_types: Vec<JType>,
        return_type: JType,
        max_locals: u16,
    ) -> Self {
        let is_constructor = method_name == "<init>";
        let is_clinit = method_name == "<clinit>";
        Self {
            class_name,
            super_name,
            method_name,
            is_static,
            is_constructor,
            is_clinit,
            param_types,
            return_type,
            max_locals,
            values: Vec::new(),
            stmts: Vec::new(),
            blocks: Vec::new(),
            regions: Vec::new(),
            vars: Vec::new(),
            entry: BlockId(0),
            root_region: None,
            param_vars: Vec::new(),
            this_var: None,
            exception_handlers: Vec::new(),
            debug_locals: Vec::new(),
            stack_map_locals: BTreeMap::new(),
            structure_error: None,
        }
    }

    pub fn alloc_value(&mut self, ty: JType, op: ValueOp, pc: Option<u32>) -> ValueId {
        let id = ValueId(self.values.len() as u32);
        self.values.push(ValueData {
            ty,
            op,
            pc,
            slot_hint: None,
            bound_var: None,
        });
        id
    }

    pub fn alloc_stmt(&mut self, stmt: Stmt, pc: Option<u32>) -> StmtId {
        let id = StmtId(self.stmts.len() as u32);
        self.stmts.push(StmtData { stmt, pc });
        id
    }

    pub fn alloc_block(&mut self, start_pc: u32, end_pc: u32) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(BasicBlock {
            id,
            start_pc,
            end_pc,
            preds: Vec::new(),
            succs: Vec::new(),
            ex_succs: Vec::new(),
            ex_preds: Vec::new(),
            is_handler_entry: false,
            phis: Vec::new(),
            stmts: Vec::new(),
            edge_copies: Vec::new(),
            terminator: Terminator::Unreachable,
        });
        id
    }

    pub fn alloc_region(&mut self, region: Region) -> RegionId {
        let id = RegionId(self.regions.len() as u32);
        self.regions.push(region);
        id
    }

    pub fn alloc_var(
        &mut self,
        name: String,
        ty: JType,
        kind: VarKind,
        slot_hint: Option<u16>,
        has_debug_name: bool,
    ) -> VarId {
        let id = VarId(self.vars.len() as u32);
        self.vars.push(VarData {
            id,
            name,
            ty,
            kind,
            slot_hint,
            has_debug_name,
        });
        id
    }

    #[inline]
    pub fn val(&self, id: ValueId) -> &ValueData {
        &self.values[id.index()]
    }

    #[inline]
    pub fn val_mut(&mut self, id: ValueId) -> &mut ValueData {
        &mut self.values[id.index()]
    }

    #[inline]
    pub fn stmt(&self, id: StmtId) -> &StmtData {
        &self.stmts[id.index()]
    }

    #[inline]
    pub fn stmt_mut(&mut self, id: StmtId) -> &mut StmtData {
        &mut self.stmts[id.index()]
    }

    #[inline]
    pub fn block(&self, id: BlockId) -> &BasicBlock {
        &self.blocks[id.index()]
    }

    #[inline]
    pub fn block_mut(&mut self, id: BlockId) -> &mut BasicBlock {
        &mut self.blocks[id.index()]
    }

    #[inline]
    pub fn region(&self, id: RegionId) -> &Region {
        &self.regions[id.index()]
    }

    #[inline]
    pub fn region_mut(&mut self, id: RegionId) -> &mut Region {
        &mut self.regions[id.index()]
    }

    #[inline]
    pub fn var(&self, id: VarId) -> &VarData {
        &self.vars[id.index()]
    }

    #[inline]
    pub fn var_mut(&mut self, id: VarId) -> &mut VarData {
        &mut self.vars[id.index()]
    }

    /// Collect all `ValueId` operands directly referenced by a `ValueOp`.
    pub fn value_operands(op: &ValueOp) -> Vec<ValueId> {
        match op {
            ValueOp::Param { .. }
            | ValueOp::CaughtException { .. }
            | ValueOp::Const(_)
            | ValueOp::Var(_)
            | ValueOp::LoadSlot { .. }
            | ValueOp::GetStatic { .. }
            | ValueOp::New { .. } => Vec::new(),
            ValueOp::Phi { inputs, .. } => inputs.iter().map(|&(_, v)| v).collect(),
            ValueOp::Unary { operand, .. }
            | ValueOp::Cast { operand, .. }
            | ValueOp::InstanceOf { operand, .. }
            | ValueOp::ArrayLength { array: operand }
            | ValueOp::GetField { object: operand, .. } => vec![*operand],
            ValueOp::Binary { lhs, rhs, .. } => vec![*lhs, *rhs],
            ValueOp::ArrayLoad { array, index, .. } => vec![*array, *index],
            ValueOp::NewObject { args, .. } | ValueOp::InvokeDynamic { args, .. } => args.clone(),
            ValueOp::NewArray { counts, .. } => counts.clone(),
            ValueOp::NewArrayInit { elements, .. } => elements.clone(),
            ValueOp::Invoke { receiver, args, .. } => {
                let mut out = Vec::with_capacity(args.len() + 1);
                if let Some(r) = receiver {
                    out.push(*r);
                }
                out.extend_from_slice(args);
                out
            }
            ValueOp::Ternary {
                cond,
                then_val,
                else_val,
            } => vec![*cond, *then_val, *else_val],
            ValueOp::StringConcat { parts } => parts.clone(),
        }
    }

    /// Replace any direct occurrence of `old` with `new` inside a `ValueOp`.
    pub fn replace_value_in_op(op: &mut ValueOp, old: ValueId, new: ValueId) {
        let rep = |v: &mut ValueId| {
            if *v == old {
                *v = new;
            }
        };
        match op {
            ValueOp::Param { .. }
            | ValueOp::CaughtException { .. }
            | ValueOp::Const(_)
            | ValueOp::Var(_)
            | ValueOp::LoadSlot { .. }
            | ValueOp::GetStatic { .. }
            | ValueOp::New { .. } => {}
            ValueOp::Phi { inputs, .. } => {
                for (_, v) in inputs {
                    rep(v);
                }
            }
            ValueOp::Unary { operand, .. }
            | ValueOp::Cast { operand, .. }
            | ValueOp::InstanceOf { operand, .. }
            | ValueOp::ArrayLength { array: operand }
            | ValueOp::GetField { object: operand, .. } => rep(operand),
            ValueOp::Binary { lhs, rhs, .. } => {
                rep(lhs);
                rep(rhs);
            }
            ValueOp::ArrayLoad { array, index, .. } => {
                rep(array);
                rep(index);
            }
            ValueOp::NewObject { args, .. }
            | ValueOp::InvokeDynamic { args, .. }
            | ValueOp::NewArray { counts: args, .. }
            | ValueOp::NewArrayInit { elements: args, .. }
            | ValueOp::StringConcat { parts: args } => {
                for v in args {
                    rep(v);
                }
            }
            ValueOp::Invoke { receiver, args, .. } => {
                if let Some(r) = receiver {
                    rep(r);
                }
                for v in args {
                    rep(v);
                }
            }
            ValueOp::Ternary {
                cond,
                then_val,
                else_val,
            } => {
                rep(cond);
                rep(then_val);
                rep(else_val);
            }
        }
    }

    pub fn replace_value_in_stmt(stmt: &mut Stmt, old: ValueId, new: ValueId) {
        let rep = |v: &mut ValueId| {
            if *v == old {
                *v = new;
            }
        };
        match stmt {
            Stmt::Eval(v)
            | Stmt::StoreSlot { value: v, .. }
            | Stmt::AssignVar { value: v, .. }
            | Stmt::CompoundAssign { rhs: v, .. }
            | Stmt::PutStatic { value: v, .. }
            | Stmt::MonitorEnter(v)
            | Stmt::MonitorExit(v) => rep(v),
            Stmt::PutField { object, value, .. } => {
                rep(object);
                rep(value);
            }
            Stmt::ArrayStore {
                array,
                index,
                value,
                ..
            } => {
                rep(array);
                rep(index);
                rep(value);
            }
            Stmt::SuperOrThisInit { args, .. } => {
                for v in args {
                    rep(v);
                }
            }
            Stmt::IncDec { .. } | Stmt::Nop => {}
        }
    }

    pub fn replace_value_in_term(term: &mut Terminator, old: ValueId, new: ValueId) {
        let rep = |v: &mut ValueId| {
            if *v == old {
                *v = new;
            }
        };
        match term {
            Terminator::CondBranch { cond, .. } => rep(cond),
            Terminator::Switch { selector, .. } => rep(selector),
            Terminator::Return(Some(v)) | Terminator::Throw(v) => rep(v),
            Terminator::Unreachable | Terminator::Goto(_) | Terminator::Return(None) => {}
        }
    }

    /// Returns true if `root` transitively reaches `target` through non-Phi `ValueOp` operands.
    pub fn value_reaches(&self, root: ValueId, target: ValueId) -> bool {
        let mut stack = vec![root];
        let mut seen = std::collections::HashSet::new();
        while let Some(v) = stack.pop() {
            if v == target {
                return true;
            }
            if !seen.insert(v) {
                continue;
            }
            let op = &self.values[v.index()].op;
            if matches!(op, ValueOp::Phi { .. }) {
                continue;
            }
            for c in Self::value_operands(op) {
                stack.push(c);
            }
        }
        false
    }

    /// Globally substitute `old` with `new` across all values, statements, and terminators.
    pub fn substitute_value(&mut self, old: ValueId, new: ValueId) {
        if old == new {
            return;
        }
        for (vi, v) in self.values.iter_mut().enumerate() {
            if vi == new.index() {
                continue;
            }
            Self::replace_value_in_op(&mut v.op, old, new);
        }
        for s in &mut self.stmts {
            Self::replace_value_in_stmt(&mut s.stmt, old, new);
        }
        for b in &mut self.blocks {
            Self::replace_value_in_term(&mut b.terminator, old, new);
        }
    }
}

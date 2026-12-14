use pyo3::{exceptions::PyValueError, prelude::*, types::PyTuple};

use crate::{
    python::compose_error,
    tensor::{DType, Dim, PrngKind, TensorError, TensorType, promotion},
};

impl From<TensorError> for PyErr {
    fn from(error: TensorError) -> Self {
        let message = compose_error(&error);
        PyValueError::new_err(message)
    }
}

#[pyclass(
    frozen,
    from_py_object,
    eq,
    eq_int,
    name = "TensorType",
    rename_all = "SCREAMING_SNAKE_CASE"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyTensorType {
    Complex64,
    Complex128,
    Float32,
    Float64,
    Int8,
    Int16,
    Int32,
    Int64,
    IntU8,
    IntU16,
    IntU32,
    IntU32x4,
    IntU64,
    Bool,
    Pauli,
}

impl From<DType> for PyTensorType {
    fn from(value: DType) -> Self {
        match value {
            DType::C128 => Self::Complex128,
            DType::C64 => Self::Complex64,
            DType::F64 => Self::Float64,
            DType::F32 => Self::Float32,
            DType::I64 => Self::Int64,
            DType::I32 => Self::Int32,
            DType::I16 => Self::Int16,
            DType::I8 => Self::Int8,
            DType::U64 => Self::IntU64,
            DType::U32 => Self::IntU32,
            DType::U16 => Self::IntU16,
            DType::U8 => Self::IntU8,
            DType::Bit => Self::Bool,
            DType::Key(kind) => match kind {
                PrngKind::Philox4x32 => Self::IntU32x4,
            },
            DType::Pauli => Self::Pauli,
        }
    }
}

impl From<PyTensorType> for DType {
    fn from(value: PyTensorType) -> Self {
        match value {
            PyTensorType::Complex64 => Self::C64,
            PyTensorType::Complex128 => Self::C128,
            PyTensorType::Float32 => Self::F32,
            PyTensorType::Float64 => Self::F64,
            PyTensorType::Int8 => Self::I8,
            PyTensorType::Int16 => Self::I16,
            PyTensorType::Int32 => Self::I32,
            PyTensorType::Int64 => Self::I64,
            PyTensorType::IntU8 => Self::U8,
            PyTensorType::IntU16 => Self::U16,
            PyTensorType::IntU32 => Self::U32,
            PyTensorType::IntU32x4 => Self::Key(PrngKind::Philox4x32),
            PyTensorType::IntU64 => Self::U64,
            PyTensorType::Bool => Self::Bit,
            PyTensorType::Pauli => Self::Pauli,
        }
    }
}

#[pymethods]
impl PyTensorType {
    pub fn promote(&self, target: PyTensorType) -> PyResult<PyTensorType> {
        let lhs = (*self).into();
        let rhs = target.into();

        promotion(lhs, rhs).map(PyTensorType::from).ok_or_else(|| {
            let rhs = self.__pyo3__repr__();
            let lhs = self.__pyo3__repr__();
            let message = format!("tensor promotion {rhs} as {lhs} not possible");
            PyValueError::new_err(message)
        })
    }
}

#[pyclass(frozen, eq, hash, name = "TensorConfig")]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PyTensorConfig(TensorType);

#[pymethods]
impl PyTensorConfig {
    #[new]
    pub fn new(r#type: PyTensorType, shape: PyShape) -> Self {
        Self(TensorType {
            dtype: r#type.into(),
            shape: shape.to_dim_vec(),
        })
    }

    #[getter]
    pub fn r#type(&self) -> PyTensorType {
        self.0.dtype.into()
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.shape.iter().map(PyDim::new))
    }
}

#[derive(Debug, Clone, FromPyObject)]
pub enum PyShape {
    #[pyo3(transparent, annotation = "int | Bound")]
    Int(PyDim),
    #[pyo3(transparent, annotation = "Sequence[int | Bound]")]
    Sequence(Vec<PyDim>),
}

impl PyShape {
    fn to_dim_vec(&self) -> Vec<Dim> {
        match self {
            PyShape::Int(dim) => vec![dim.to_dim()],
            PyShape::Sequence(dims) => dims.iter().map(PyDim::to_dim).collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, FromPyObject, IntoPyObject)]
pub enum PyDim {
    #[pyo3(transparent, annotation = "int")]
    Fixed(usize),
    #[pyo3(transparent, annotation = "Bound")]
    Bound(PyBound),
}

impl PyDim {
    fn new(dim: &Dim) -> Self {
        match dim {
            Dim::Fixed(size) => Self::Fixed(*size),
            Dim::Bounded { max } => Self::Bound(PyBound { max: *max }),
        }
    }

    fn to_dim(&self) -> Dim {
        match self {
            Self::Fixed(size) => Dim::Fixed(*size),
            Self::Bound(bound) => Dim::Bounded { max: bound.max },
        }
    }
}

#[pyclass(frozen, from_py_object, eq, hash, name = "Bound")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyBound {
    #[pyo3(get)]
    max: usize,
}

use std::sync::Arc;

use pyo3::{exceptions::PyValueError, ffi::PyObject, prelude::*, types::PyNone};

use crate::tensor::{DType, Dim, PrngKind, Tensor, TensorType, promotion};

#[pyclass(
    frozen,
    from_py_object,
    eq,
    eq_int,
    hash,
    name = "DType",
    rename_all = "SCREAMING_SNAKE_CASE"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyDType {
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
    Bit,
    Pauli,
}

impl From<DType> for PyDType {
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
            DType::Bit => Self::Bit,
            DType::Key(kind) => match kind {
                PrngKind::Philox4x32 => Self::IntU32x4,
            },
            DType::Pauli => Self::Pauli,
        }
    }
}

impl From<PyDType> for DType {
    fn from(value: PyDType) -> Self {
        match value {
            PyDType::Complex64 => Self::C64,
            PyDType::Complex128 => Self::C128,
            PyDType::Float32 => Self::F32,
            PyDType::Float64 => Self::F64,
            PyDType::Int8 => Self::I8,
            PyDType::Int16 => Self::I16,
            PyDType::Int32 => Self::I32,
            PyDType::Int64 => Self::I64,
            PyDType::IntU8 => Self::U8,
            PyDType::IntU16 => Self::U16,
            PyDType::IntU32 => Self::U32,
            PyDType::IntU32x4 => Self::Key(PrngKind::Philox4x32),
            PyDType::IntU64 => Self::U64,
            PyDType::Bit => Self::Bit,
            PyDType::Pauli => Self::Pauli,
        }
    }
}

#[pymethods]
impl PyDType {
    pub fn promote(&self, target: PyDType) -> PyResult<PyDType> {
        let a = (*self).into();
        let b = target.into();

        promotion(a, b).map(PyDType::from).ok_or_else(|| {
            let a = self.__pyo3__repr__();
            let b = self.__pyo3__repr__();
            let message = format!("promotion invalid for {a} and {b}");
            PyValueError::new_err(message)
        })
    }
}

#[pyclass(frozen, eq, hash, name = "TensorType")]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PyTensorType(TensorType);

#[pymethods]
impl PyTensorType {
    #[new]
    pub fn new(r#type: PyDType, shape: PyShape) -> Self {
        Self(TensorType {
            dtype: r#type.into(),
            shape: shape.to_dim_vec(),
        })
    }

    #[getter]
    pub fn r#type(&self) -> PyDType {
        self.0.dtype.into()
    }

    #[getter]
    pub fn shape(&self) -> Vec<PyDim> {
        self.0.shape.iter().map(PyDim::new).collect()
    }
}

#[derive(Debug, Clone, FromPyObject)]
pub enum PyShape {
    #[pyo3(annotation = "int | Bound")]
    Scalar(PyDim),
    #[pyo3(annotation = "Sequence[int | Bound]")]
    Sequence(Vec<PyDim>),
}

impl PyShape {
    fn to_dim_vec(&self) -> Vec<Dim> {
        match self {
            PyShape::Scalar(dim) => vec![dim.to_dim()],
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

#[pyclass(frozen, eq, name = "Tensor")]
#[derive(Debug, Clone, PartialEq)]
pub struct PyTensor(Arc<Tensor>);

#[pymethods]
impl PyTensor {
    pub fn dtype(&self) -> PyDType {
        self.0.dtype().into()
    }

    pub fn shape(&self) -> &[usize] {
        self.0.shape()
    }

    pub fn pow(&self, other: &PyTensor) -> PyResult<Self> {
        let tensor = self.0.pow(&other.0)?;
        Ok(Self(Arc::new(tensor)))
    }

    pub fn broadcast(&self, shape: Vec<usize>) -> PyResult<Self> {
        let tensor = self.0.broadcast_to(&shape)?;
        Ok(Self(Arc::new(tensor)))
    }

    pub fn cast(&self, target: PyDType) -> PyResult<Self> {
        const INVALID: &[PyDType] = &[PyDType::Pauli, PyDType::IntU32x4];

        let a = self.dtype();
        let b = target;

        if INVALID.contains(&a) || INVALID.contains(&b) {
            let a = a.__pyo3__repr__();
            let b = b.__pyo3__repr__();
            let message = format!("cast invalid for {a} as {b}");
            Err(PyValueError::new_err(message))
        } else {
            let tensor = self.0.cast(target.into());
            Ok(Self(Arc::new(tensor)))
        }
    }

    pub fn __getitem__<'py>(&self, py: Python<'py>, i: isize) -> PyResult<Bound<'py, PyAny>> {
        todo!()
    }

    pub fn __iter__(&self) -> PyResult<PyTensorIter> {
        todo!()
    }
}

#[pyclass(name = "TensorIter")]
#[derive(Debug, Clone)]
pub struct PyTensorIter {
    tensor: Arc<Tensor>,
    i: usize,
}

#[pymethods]
impl PyTensorIter {
    pub fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    pub fn __next__<'py>(&mut self, py: Python<'py>) -> Option<Bound<'py, PyAny>> {
        todo!()
    }
}

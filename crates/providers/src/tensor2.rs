use std::{
    ops::{Add, BitAnd, BitOr, BitXor, Mul, Sub},
    result,
};

use ndarray::{ArcArrayD, Axis, ShapeError, Zip};
use num_complex::{Complex32, Complex64};
use thiserror::Error;

pub type Result<T> = result::Result<T, TensorError>;

#[derive(Debug, Error)]
pub enum TensorError {
    #[error("shape error")]
    Shape(#[from] ShapeError),
    #[error("shapes not compatible for broadcast")]
    Broadcast,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor<T> {
    data: ArcArrayD<T>,
}

impl<T: Value> Tensor<T> {
    pub fn new(values: impl IntoIterator<Item = T>, shape: &[usize]) -> Result<Self> {
        let values = values.into_iter().collect();
        let data = ArcArrayD::from_shape_vec(shape, values)?;
        Ok(Self { data })
    }
}

impl<T> Tensor<T> {
    pub fn shape(&self) -> &[usize] {
        self.data.shape()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Entry<T> {
    Scalar(T),
    Tensor(Tensor<T>),
}

impl<T: Clone> Tensor<T> {
    pub fn get(&self, index: usize) -> Option<Entry<T>> {
        match self.data.ndim() {
            0 => None,
            1 => self.data.get(index).cloned().map(Entry::Scalar),
            2.. => {
                let len = *self.shape().first().expect("has 2+ dimensions");
                (index < len).then(|| {
                    let mut tensor = self.clone();
                    tensor.data.index_axis_inplace(Axis(0), index);
                    Entry::Tensor(tensor)
                })
            }
        }
    }

    pub fn cast<U>(&self) -> Tensor<U>
    where
        U: Value + Clone + From<T>,
    {
        let values = self.data.iter().cloned().map(U::from);
        Tensor::new(values, self.shape()).expect("values fit shape")
    }
}

impl<T: Copy + Add<Output = T>> Tensor<T> {
    pub fn broadcast_add(&self, rhs: &Self) -> Result<Self> {
        broadcast_map(self, rhs, |&a, &b| a + b)
    }
}

impl<T: Copy + Sub<Output = T>> Tensor<T> {
    pub fn broadcast_sub(&self, rhs: &Self) -> Result<Self> {
        broadcast_map(self, rhs, |&a, &b| a - b)
    }
}

impl<T: Copy + Mul<Output = T>> Tensor<T> {
    pub fn broadcast_mul(&self, rhs: &Self) -> Result<Self> {
        broadcast_map(self, rhs, |&a, &b| a * b)
    }
}

impl<T: Copy + Div<Output = T>> Tensor<T> {
    pub fn broadcast_div(&self, rhs: &Self) -> Result<Self> {
        broadcast_map(self, rhs, |&a, &b| a.div(b))
    }
}

impl<T: Copy + Rem<Output = T>> Tensor<T> {
    pub fn broadcast_rem(&self, rhs: &Self) -> Result<Self> {
        broadcast_map(self, rhs, |&a, &b| a.rem(b))
    }
}

impl<T: Copy + BitAnd<Output = T>> Tensor<T> {
    pub fn broadcast_and(&self, rhs: &Self) -> Result<Self> {
        broadcast_map(self, rhs, |&a, &b| a & b)
    }
}

impl<T: Copy + BitXor<Output = T>> Tensor<T> {
    pub fn broadcast_xor(&self, rhs: &Self) -> Result<Self> {
        broadcast_map(self, rhs, |&a, &b| a ^ b)
    }
}

impl<T: Copy + BitOr<Output = T>> Tensor<T> {
    pub fn broadcast_or(&self, rhs: &Self) -> Result<Self> {
        broadcast_map(self, rhs, |&a, &b| a | b)
    }
}

fn broadcast_map<T, F>(a: &Tensor<T>, b: &Tensor<T>, f: F) -> Result<Tensor<T>>
where
    T: Clone,
    F: FnMut(&T, &T) -> T,
{
    let shape = broadcast_shape(a.shape(), b.shape())?;

    let a = a
        .data
        .broadcast(shape.clone())
        .expect("computed shape is compatible");

    let b = b
        .data
        .broadcast(shape)
        .expect("computed shape is compatible");

    let data = Zip::from(a).and(b).map_collect(f).into_shared();
    Ok(Tensor { data })
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    align_axes(a, b, 1)
        .map(|pair| match pair {
            (x, y) if x == y => Ok(x),
            (1, y) => Ok(y),
            (x, 1) => Ok(x),
            _ => Err(TensorError::Broadcast),
        })
        .collect()
}

fn align_axes(a: &[usize], b: &[usize], pad: usize) -> impl Iterator<Item = (usize, usize)> {
    let max_dim = a.len().max(b.len());
    let (a_offset, b_offset) = (max_dim - a.len(), max_dim - b.len());
    (0..max_dim).map(move |i| {
        let a_axis = i.checked_sub(a_offset).map_or(pad, |j| a[j]);
        let b_axis = i.checked_sub(b_offset).map_or(pad, |j| b[j]);
        (a_axis, b_axis)
    })
}

pub trait Div<Rhs = Self>: Value {
    type Output;

    fn div(self, rhs: Rhs) -> Self::Output;
}

pub trait Rem<Rhs = Self>: Value {
    type Output;

    fn rem(self, rhs: Self) -> Self::Output;
}

macro_rules! impl_div_or_zero {
    ($t:ident) => {
        impl Div for $t {
            type Output = Self;

            fn div(self, rhs: Self) -> Self::Output {
                if rhs == 0 { 0 } else { self / rhs }
            }
        }

        impl Rem for $t {
            type Output = Self;

            fn rem(self, rhs: Self) -> Self::Output {
                if rhs == 0 { 0 } else { self % rhs }
            }
        }
    };
}

impl_div_or_zero!(u8);
impl_div_or_zero!(u16);
impl_div_or_zero!(u32);
impl_div_or_zero!(u64);
impl_div_or_zero!(i8);
impl_div_or_zero!(i16);
impl_div_or_zero!(i32);
impl_div_or_zero!(i64);

macro_rules! impl_div_float {
    ($t:ident) => {
        impl Div for $t {
            type Output = Self;

            fn div(self, rhs: Self) -> Self::Output {
                self / rhs
            }
        }

        impl Rem for $t {
            type Output = Self;

            fn rem(self, rhs: Self) -> Self::Output {
                self / rhs
            }
        }
    };
}

impl_div_float!(f32);
impl_div_float!(f64);

impl Div for Complex32 {
    type Output = Self;

    fn div(self, rhs: Self) -> Self::Output {
        self / rhs
    }
}

impl Div for Complex64 {
    type Output = Self;

    fn div(self, rhs: Self) -> Self::Output {
        self / rhs
    }
}

pub trait Value: seal::Sealed {}

impl Value for u8 {}
impl Value for u16 {}
impl Value for u32 {}
impl Value for u64 {}
impl Value for i8 {}
impl Value for i16 {}
impl Value for i32 {}
impl Value for i64 {}
impl Value for f32 {}
impl Value for f64 {}
impl Value for Complex32 {}
impl Value for Complex64 {}

impl seal::Sealed for u8 {}
impl seal::Sealed for u16 {}
impl seal::Sealed for u32 {}
impl seal::Sealed for u64 {}
impl seal::Sealed for i8 {}
impl seal::Sealed for i16 {}
impl seal::Sealed for i32 {}
impl seal::Sealed for i64 {}
impl seal::Sealed for f32 {}
impl seal::Sealed for f64 {}
impl seal::Sealed for Complex32 {}
impl seal::Sealed for Complex64 {}

mod seal {
    pub trait Sealed {}
}

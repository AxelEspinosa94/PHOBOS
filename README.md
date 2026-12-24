# PHOBOS Project

[![CI](https://github.com/AxelEspinosa94/PHOBOS-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/AxelEspinosa94/PHOBOS-ML/actions/workflows/ci.yml)
[![Version](https://img.shields.io/github/v/tag/AxelEspinosa94/PHOBOS-ML?label=version)](https://github.com/AxelEspinosa94/PHOBOS-ML/tags)
![Coverage](https://img.shields.io/badge/coverage-lcov-blue.svg)
![Valgrind](https://img.shields.io/badge/memory%20check-valgrind-critical.svg)
![Static Library](https://img.shields.io/badge/library-.a-blue.svg)
![Shared Library](https://img.shields.io/badge/library-.so-green.svg)
![Auto Tagging](https://img.shields.io/badge/release-auto--tagging-purple.svg)
![Tests](https://img.shields.io/badge/tests-automated-success.svg)
![Language](https://img.shields.io/badge/language-C-blue.svg)
![Build](https://img.shields.io/badge/build-Makefile-orange.svg)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20WSL2-green.svg)
![License](https://img.shields.io/badge/license-MIT-yellow.svg)
![Status](https://img.shields.io/badge/status-Active-success.svg)

<p align="center">
  <img src="assets/images/PHOBOS-logo.png" width="400" alt="PHOBOS logo">
</p>

<p align="center"><b>A tensor engine written from scratch in pure C.</b></p>

---

<a id="contents"></a>

<table>
<tr>
<td>

<p><b>📑&nbsp; Contents</b></p>

<b>1</b>&nbsp;&nbsp;<a href="#about">About</a><br>
<b>2</b>&nbsp;&nbsp;<a href="#architecture">Architecture</a><br>
&emsp;&emsp;<b>2.1</b>&nbsp;&nbsp;<a href="#module-dependencies">Module dependencies</a><br>
&emsp;&emsp;<b>2.2</b>&nbsp;&nbsp;<a href="#naming-conventions">Naming conventions</a><br>
<b>3</b>&nbsp;&nbsp;<a href="#project-structure">Project Structure</a><br>
<b>4</b>&nbsp;&nbsp;<a href="#getting-started">Getting Started</a><br>
&emsp;&emsp;<b>4.1</b>&nbsp;&nbsp;<a href="#requirements">Requirements</a><br>
&emsp;&emsp;<b>4.2</b>&nbsp;&nbsp;<a href="#build">Build</a><br>
&emsp;&emsp;<b>4.3</b>&nbsp;&nbsp;<a href="#running-tests">Running Tests</a><br>
&emsp;&emsp;<b>4.4</b>&nbsp;&nbsp;<a href="#dev-environment">Development Environment (VSCode + WSL)</a><br>
<b>5</b>&nbsp;&nbsp;<a href="#phobos-core">PHOBOS Core</a><br>
&emsp;&emsp;<b>5.1</b>&nbsp;&nbsp;<a href="#core-overview">Overview</a><br>
&emsp;&emsp;<b>5.2</b>&nbsp;&nbsp;<a href="#core-tensors">Tensors</a><br>
&emsp;&emsp;<b>5.3</b>&nbsp;&nbsp;<a href="#core-operations">Operations</a><br>
&emsp;&emsp;<b>5.4</b>&nbsp;&nbsp;<a href="#core-activations">Activation Functions</a><br>
&emsp;&emsp;<b>5.5</b>&nbsp;&nbsp;<a href="#core-data-io">Data I/O (CSV)</a><br>
<b>6</b>&nbsp;&nbsp;<a href="#phobos-ml">PHOBOS ML</a><br>
&emsp;&emsp;<b>6.1</b>&nbsp;&nbsp;<a href="#ml-overview">Overview</a><br>
&emsp;&emsp;<b>6.2</b>&nbsp;&nbsp;<a href="#ml-logistic-regression">Logistic Regression</a><br>
&emsp;&emsp;<b>6.3</b>&nbsp;&nbsp;<a href="#ml-loss">Loss Functions</a><br>
&emsp;&emsp;<b>6.4</b>&nbsp;&nbsp;<a href="#ml-optimizers">Optimizers</a><br>
&emsp;&emsp;<b>6.5</b>&nbsp;&nbsp;<a href="#ml-training">Training</a><br>
&emsp;&emsp;<b>6.6</b>&nbsp;&nbsp;<a href="#ml-model-io">Model Persistence</a><br>
&emsp;&emsp;<b>6.7</b>&nbsp;&nbsp;<a href="#ml-basic-usage">Basic Usage</a><br>
&emsp;&emsp;<b>6.8</b>&nbsp;&nbsp;<a href="#ml-spam-classifier">Use Case: Spam Classifier</a><br>
<b>7</b>&nbsp;&nbsp;<a href="#tlaloc">TLALOC</a><br>
&emsp;&emsp;<b>7.1</b>&nbsp;&nbsp;<a href="#tlaloc-overview">Overview</a><br>
&emsp;&emsp;<b>7.2</b>&nbsp;&nbsp;<a href="#tlaloc-methodology">Methodology</a>&nbsp;<sub><i>(TBD)</i></sub><br>
&emsp;&emsp;<b>7.3</b>&nbsp;&nbsp;<a href="#tlaloc-basic-usage">Basic Usage</a>&nbsp;<sub><i>(TBD)</i></sub><br>
&emsp;&emsp;<b>7.4</b>&nbsp;&nbsp;<a href="#tlaloc-couette">Use Case I: Couette Flow</a><br>
&emsp;&emsp;<b>7.5</b>&nbsp;&nbsp;<a href="#tlaloc-poiseuille">Use Case II: Plane Poiseuille Flow</a><br>
&emsp;&emsp;<b>7.6</b>&nbsp;&nbsp;<a href="#tlaloc-stokes">Use Case III: Stokes' First Problem</a><br>
<b>8</b>&nbsp;&nbsp;<a href="#documentation">Documentation</a><br>
<b>9</b>&nbsp;&nbsp;<a href="#roadmap">Roadmap</a><br>
<b>10</b>&nbsp;<a href="#contributing">Contributing</a><br>
<b>11</b>&nbsp;<a href="#license">License</a><br>
<b>12</b>&nbsp;<a href="#references">References</a><br>
<b>13</b>&nbsp;<a href="#acknowledgements">Acknowledgements</a>

</td>
</tr>
</table>

---

<a id="about"></a>

## 🔭 About

**PHOBOS** is a tensor engine written from scratch in pure C, with no external
dependencies. It started as a learning project: instead of treating frameworks
like PyTorch or NumPy as black boxes, PHOBOS rebuilds their core ideas
(memory layout, strides, broadcasting, numerically stable activations,
gradient descent) one function at a time, with every design decision documented.

On top of the engine sit domain modules:

| Module | What it does |
|---|---|
| **PHOBOS Core** | Tensors, element-wise and matrix operations, activations and CSV I/O |
| **PHOBOS ML** | Logistic regression, binary cross-entropy, SGD, training loop and model persistence |
| **TLALOC** | *Tensor Library for Analysis of Continuum Systems*: canonical viscous flow problems (Couette, Poiseuille, Stokes) validated against their analytical solutions *(planned)* |

Design goals:

- **Modularity** — each module is a separate library with explicit, one-way dependencies
- **Performance** — minimal overhead, close to the metal
- **Interoperability** — built to integrate with Python (ctypes/cffi) and Java (JNI)
- **Extensibility** — new domain modules can be added without touching the core

PHOBOS is part of a broader ecosystem that will connect the C engine with
Python (ctypes) for user interfaces, and with Java and Spark (JNI and custom
MLlib Transformers and Estimators) for distributed workloads.

> **Status:** educational and experimental. The core is functional and
> documented, and is currently going through a hardening phase (module
> separation, input validation, `float64` support) before TLALOC development
> begins. Not intended for production use yet.

---

<a id="architecture"></a>

## 🏗️ Architecture

<a id="module-dependencies"></a>

### Module dependencies

In the target architecture, every module compiles into its own static (`.a`)
and shared (`.so`) library. Dependencies point in one direction only: modules
depend on the core, the core depends on nothing, and modules never depend on
each other.

```
                ┌──────────────────────┐
                │     PHOBOS Core      │
                │   libphobos.a / .so  │
                │   tensor · ops       │
                └──────────┬───────────┘
                           │
             ┌─────────────┴─────────────┐
             │                           │
  ┌──────────▼───────────┐    ┌──────────▼───────────┐
  │      PHOBOS ML       │    │        TLALOC        │
  │  libphobos_ml.a/.so  │    │   libtlaloc.a / .so  │
  │  model · optimizer   │    │   fluid mechanics    │
  └──────────────────────┘    └──────────┬───────────┘
                                         │
                              ┌──────────▼───────────┐
                              │   Python UI (ctypes) │
                              └──────────────────────┘
```

Because TLALOC never links `libphobos_ml`, changes to the ML module cannot
affect fluid mechanics, and vice versa.

> **Current state:** Core and ML are still compiled together into a single
> library, `libphobosml`. Splitting them is part of the hardening EPIC.

<a id="naming-conventions"></a>

### Naming conventions

C has no namespaces, so each module will scope its public API in two ways:

| Module      | Header include                 | Symbol prefix  |
|-------------|--------------------------------|----------------|
| PHOBOS Core | `#include <phobos/tensor.h>`   | `phobos_`      |
| PHOBOS ML   | `#include <phobos_ml/model.h>` | `phobos_ml_`   |
| TLALOC      | `#include <tlaloc/couette.h>`  | `tlaloc_`      |

This prevents symbol collisions when several shared libraries are loaded into
the same Python process. The current API still uses unprefixed names
(`tensor_create`, `train_loop`, …); the rename is part of the hardening EPIC.

---

<a id="project-structure"></a>

## 📁 Project Structure

Current layout:

```
PHOBOS-ML/
│
├── include/                    # Public headers
├── src/                        # Engine implementation (Core + ML)
├── tests/                      # Unit tests: tests/test_<name>.c
├── examples/
│   └── spam_classifier/        # End-to-end ML example
├── docs/                       # Bilingual API documentation (EN / ES)
├── assets/images/              # Logo and figures
├── build/                      # Compiled artifacts (ignored by Git)
│
├── Makefile
├── .clang-format
├── README.md
└── LICENSE
```

<details>
<summary><b>Target layout (hardening EPIC)</b></summary>

```
PHOBOS/
│
├── core/                       # PHOBOS Core → libphobos
│   ├── include/phobos/
│   ├── src/
│   ├── tests/
│   └── Makefile
│
├── ml/                         # PHOBOS ML → libphobos_ml (depends on core)
│   ├── include/phobos_ml/
│   ├── src/
│   ├── tests/
│   ├── examples/
│   └── Makefile
│
├── tlaloc/                     # TLALOC → libtlaloc (depends on core)
│   ├── include/tlaloc/
│   │   ├── tlaloc.h            # Umbrella header
│   │   ├── couette.h
│   │   ├── poiseuille.h
│   │   └── stokes.h
│   ├── src/
│   ├── tests/
│   ├── examples/
│   └── Makefile
│
├── bindings/
│   └── python/                 # ctypes wrapper + Python UI for TLALOC
│
├── docs/
├── build/
│
├── Makefile                    # Top-level: delegates to each module's Makefile
├── README.md
└── .gitignore
```

</details>

---

<a id="getting-started"></a>

## 🚀 Getting Started

PHOBOS is developed on Linux. On Windows, install Ubuntu 24.04 under WSL2 and
follow the steps below (see also
[Development Environment](#dev-environment)).

<a id="requirements"></a>

### Requirements

PHOBOS is written in pure C11 with no third-party dependencies. It should build
on any Linux distribution with a C11 compiler and GNU Make. It is developed on
**Ubuntu 24.04 LTS (WSL2)** and tested in CI on `ubuntu-latest`.

| Tool | Purpose | Required | Tested with |
|---|---|---|---|
| GCC (C11) | Compiler | ✅ | 13.3.0 |
| GNU Make | Build system | ✅ | 4.3 |
| binutils (`ar`, `ld`) | Static (`.a`) and shared (`.so`) libraries | ✅ | Ubuntu 24.04 default |
| libm | Math functions (`-lm`), included with glibc | ✅ | Ubuntu 24.04 default |
| GDB | Debugging | Development | — |
| clang-format 18 | Code formatting (`make format`) | Development | 18 |
| Valgrind | Memory checks | CI only (GitHub Actions) | — |
| gcov / lcov | Test coverage reports | CI only (GitHub Actions) | — |
| Python 3.12 + pandas + numpy | Spam classifier preprocessing | Example only | 3.12 |

**Install on Ubuntu / WSL:**

```bash
sudo apt update
sudo apt install build-essential gdb    # gcc, make, binutils, debugger
sudo apt install clang-format-18        # code formatting
```

**Spam classifier example (optional):**

```bash
sudo apt install python3.12-venv
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy
```

> MSVC is not supported: the code relies on C99/C11 features such as
> variable-length arrays.

<a id="build"></a>

### Build

Clone the repository and build from its root:

```bash
git clone https://github.com/AxelEspinosa94/PHOBOS-ML.git
cd PHOBOS-ML
make lib
```

| Command | Produces | Description |
|---|---|---|
| `make` | `build/phobosml` | Builds the engine and the main binary |
| `make lib` | `build/libphobosml.a` | Static library |
| `make shared` | `build/libphobosml.so` | Shared library (used by the Python bindings) |
| `make build/<name>` | `build/<name>` | Builds a test or example program (see below) |
| `make format` | — | Formats `src/`, `tests/` and `include/` with clang-format 18 |
| `make clean` | — | Removes object files, the main binary and test binaries |

> **Shared library:** `make shared` compiles with `-fPIC`, but Make does not
> rebuild object files that already exist. If you built anything else first,
> run `make clean && make shared`.

To use Clang instead of GCC:

```bash
make lib CC=clang
```

#### Using PHOBOS in your own program

Link against the static library:

```bash
make lib
gcc main.c -I include -L build -lphobosml -lm -o main
./main
```

Or against the shared library, in which case the loader must be able to find
it at runtime:

```bash
make clean && make shared
gcc main.c -I include -L build -lphobosml -lm -o main
LD_LIBRARY_PATH=build ./main
```

> `-lm` is required: PHOBOS uses the C math library (`expf`, `logf`).
> If both `libphobosml.a` and `libphobosml.so` exist in `build/`, the linker
> picks the shared one.

<a id="running-tests"></a>

### Running Tests

Every file `tests/test_<name>.c` builds into its own binary `build/test_<name>`:

```bash
make build/test_tensor
./build/test_tensor
```

Run the whole suite:

```bash
for t in tests/test_*.c; do
    name=$(basename "$t" .c)
    make "build/$name" && "./build/$name" || break
done
```

In CI, every test also runs under Valgrind, and coverage is reported with lcov.

<a id="dev-environment"></a>

### Development Environment (VSCode + WSL)

#### 1. Install the VSCode extension

In VSCode, go to **Extensions** and install the **WSL** extension (by Microsoft).

#### 2. Open Ubuntu in VSCode

In Windows, open VSCode, press `Ctrl + Shift + P` and run:

```
WSL: Connect to WSL using distro
```

Then select Ubuntu.

#### 3. Clone and open the project

In the Ubuntu terminal:

```bash
sudo apt install git
git clone https://github.com/AxelEspinosa94/PHOBOS-ML.git
cd PHOBOS-ML
code .
```

VSCode opens **inside Ubuntu**, using Linux compilers, paths and terminals.

<p align="right"><a href="#contents">↑ Back to contents</a></p>

---

<a id="phobos-core"></a>

## 🧮 PHOBOS Core

<a id="core-overview"></a>

### Overview

The core is built around `tensor_t`, an n-dimensional array described by its
`dtype`, `shape`, `strides` (in bytes), total `size` and `bytes`, and an
`owns_data` flag that distinguishes tensors that own their buffer from
non-owning views over caller memory. Tensors are stored in row-major (C) order.

Operations currently support `float32`; `float64` support is planned.

<a id="core-tensors"></a>

### Tensors

Tensors are created with `tensor_create` (allocates and owns its data) or
`tensor_from_data` (wraps an existing buffer without copying it), and released
with `tensor_free`. Utility functions report element sizes, check memory
layout, print metadata and compare tensors.

📄 [Tensor utilities](docs/tensor_utilities.md) · [Español](docs/tensor_utilities.es.md)

<a id="core-operations"></a>

### Operations

- **Linear algebra:** `tensor_matmul`.
- **Element-wise with NumPy-style broadcasting:** `tensor_add`, `tensor_sub`, `tensor_mul`.
- **Reductions:** `tensor_sum`, `tensor_mean`, `tensor_max`.

📄 [Operations](docs/tensor_ops.md) · [Español](docs/tensor_ops.es.md)

<a id="core-activations"></a>

### Activation Functions

`tensor_relu`, `tensor_sigmoid` (numerically stable two-branch form) and
`tensor_softmax` (over the last dimension, overflow-safe). Each returns a new
tensor and leaves its input untouched.

📄 [Activation functions](docs/activations.md) · [Español](docs/activations.es.md)

<a id="core-data-io"></a>

### Data I/O (CSV)

`tensor_load_csv` reads a numeric CSV file into a 2-D `float32` tensor,
optionally skipping a header line. `tensor_save_csv` writes a 2-D tensor back
to CSV.

📄 [Data I/O](docs/data_io.md) · [Español](docs/data_io.es.md)

<p align="right"><a href="#contents">↑ Back to contents</a></p>

---

<a id="phobos-ml"></a>

## 🧠 PHOBOS ML

<p align="center">
  <img src="assets/images/PHOBOS-ML-logo.png" width="400" alt="PHOBOS logo">
</p>

<a id="ml-overview"></a>

### Overview

PHOBOS ML implements binary classification with logistic regression. One
training step chains four functions:

```
X, W, b ───────► tensor_logreg_forward ───► y_hat
y, y_hat ──────► tensor_bce_loss ─────────► loss
X, y, y_hat ───► tensor_logreg_gradients ─► dW, db
W, b, dW, db ──► optimizer_sgd_step ──────► W, b updated in place
```

<a id="ml-logistic-regression"></a>

### Logistic Regression

`tensor_logreg_forward` computes $\hat{y} = \sigma(XW + b)$.
`tensor_logreg_gradients` computes the gradients of the binary cross-entropy
with respect to the weights and bias.

📄 [Gradients](docs/gradients.md) · [Español](docs/gradients.es.md)

<a id="ml-loss"></a>

### Loss Functions

`tensor_bce_loss` computes the mean binary cross-entropy, clamping predictions
to $[10^{-7},\ 1 - 10^{-7}]$ to avoid $\log(0)$.

📄 [Loss functions](docs/loss.md) · [Español](docs/loss.es.md)

<a id="ml-optimizers"></a>

### Optimizers

`optimizer_sgd_step` performs one gradient-descent update on the weights and
the bias, in place.

📄 [Optimizers](docs/optimizer.md) · [Español](docs/optimizer.es.md)

<a id="ml-training"></a>

### Training

`train_loop` runs full-batch gradient descent for a given number of epochs and
prints the loss after each one. `tensor_logreg_train_step` performs a single
iteration.

> Known issues in the current training functions are documented in
> [train.md](docs/train.md) and tracked in the hardening EPIC.

📄 [Training](docs/train.md) · [Español](docs/train.es.md)

<a id="ml-model-io"></a>

### Model Persistence

`model_save` writes the weights and bias to a binary file; `model_load` reads
them back into a pre-allocated tensor of the same shape.

📄 [Model persistence](docs/model_io.md) · [Español](docs/model_io.es.md)

<a id="ml-basic-usage"></a>

### Basic Usage

```c
#include "tensor.h"
#include "data_io.h"
#include "train.h"
#include "model_io.h"

int main(void) {
    tensor_t* X = tensor_load_csv("X.csv", 1);   /* features (m, n), skip header */
    tensor_t* y = tensor_load_csv("y.csv", 1);   /* labels   (m, 1) */

    int w_shape[2] = {X->shape[1], 1};
    tensor_t* W = tensor_create(DTYPE_FLOAT32, 2, w_shape);
    for (size_t i = 0; i < W->size; ++i)
        ((float*)W->data)[i] = 0.0f;
    float b = 0.0f;

    train_loop(X, y, W, &b, 0.03f, 2500);         /* learning rate, epochs */
    model_save("model.bin", W, b);

    tensor_free(X);
    tensor_free(y);
    tensor_free(W);
    return 0;
}
```

<a id="ml-spam-classifier"></a>

### Use Case: Spam Classifier

An end-to-end example that classifies SMS messages as spam or ham, from raw
text to a trained model:

| Stage | Program | Output |
|---|---|---|
| 1. Preprocessing | `preprocess.py` | `vocabulary.txt`, `X.csv`, `y.csv` |
| 2. Training | `train_spam` | `spam_model.bin` |
| 3. Evaluation | `accuracy` | Confusion matrix and accuracy |
| 4. Prediction | `predict_spam` | Spam probability for one message |

Run it from the repository root:

```bash
python3 examples/spam_classifier/preprocess.py
make build/train_spam   && ./build/train_spam
make build/accuracy     && ./build/accuracy
make build/predict_spam && ./build/predict_spam
```

The model reaches about **96% accuracy** on the training data, against an
86.6% baseline (the share of non-spam messages).

📄 [Spam classifier](docs/spam_classifier.md) · [Español](docs/spam_classifier.es.md)

<p align="right"><a href="#contents">↑ Back to contents</a></p>

---

<a id="tlaloc"></a>

## 🌊 TLALOC

<a id="tlaloc-overview"></a>

<p align="center">
  <img src="assets/images/TLALOC-logo.png" width="400" alt="PHOBOS logo">
</p>

### Overview

TLALOC (*Tensor Library for Analysis of Continuum Systems*) will solve
classical incompressible, viscous, Newtonian flows for which analytical
solutions exist, so that every numerical result can be verified against a
closed form. Development begins after the PHOBOS Core hardening phase.

<a id="tlaloc-methodology"></a>

### Methodology

*Coming soon.*

<a id="tlaloc-basic-usage"></a>

### Basic Usage

*Coming soon.*

<a id="tlaloc-couette"></a>

### Use Case I: Couette Flow

Steady flow between two infinite parallel plates separated by a distance $h$,
with the upper plate moving at constant velocity $U$ and the lower plate fixed.
With no imposed pressure gradient, the velocity profile is linear:

$$
u(y) = U\,\frac{y}{h}
$$

With an imposed pressure gradient $\frac{dp}{dx}$, the profile combines the
shear-driven and pressure-driven parts:

$$
u(y) = U\,\frac{y}{h} - \frac{h^2}{2\mu}\frac{dp}{dx}\,\frac{y}{h}\left(1 - \frac{y}{h}\right)
$$

<a id="tlaloc-poiseuille"></a>

### Use Case II: Plane Poiseuille Flow

Steady, pressure-driven flow between two fixed infinite parallel plates. The
velocity profile is parabolic:

$$
u(y) = -\frac{1}{2\mu}\frac{dp}{dx}\,y\,(h - y)
$$

with maximum velocity at the channel centerline, $y = h/2$.

<a id="tlaloc-stokes"></a>

### Use Case III: Stokes' First Problem

An infinite flat plate in a fluid at rest is suddenly set in motion at
velocity $U$ at $t = 0$. Momentum diffuses into the fluid according to

$$
\frac{\partial u}{\partial t} = \nu\,\frac{\partial^2 u}{\partial y^2}
$$

whose similarity solution is

$$
u(y,t) = U\,\operatorname{erfc}\!\left(\frac{y}{2\sqrt{\nu t}}\right)
$$

This is the first time-dependent problem in TLALOC and the first one that
requires time integration in the numerical solver.

<p align="right"><a href="#contents">↑ Back to contents</a></p>

---

<a id="documentation"></a>

## 📚 Documentation

| Module | Topic | English | Español |
|---|---|---|---|
| Core | Tensor utilities | [tensor_utilities.md](docs/tensor_utilities.md) | [tensor_utilities.es.md](docs/tensor_utilities.es.md) |
| Core | Operations | [tensor_ops.md](docs/tensor_ops.md) | [tensor_ops.es.md](docs/tensor_ops.es.md) |
| Core | Activation functions | [activations.md](docs/activations.md) | [activations.es.md](docs/activations.es.md) |
| Core | Data I/O (CSV) | [data_io.md](docs/data_io.md) | [data_io.es.md](docs/data_io.es.md) |
| ML | Loss functions | [loss.md](docs/loss.md) | [loss.es.md](docs/loss.es.md) |
| ML | Gradients | [gradients.md](docs/gradients.md) | [gradients.es.md](docs/gradients.es.md) |
| ML | Optimizers | [optimizer.md](docs/optimizer.md) | [optimizer.es.md](docs/optimizer.es.md) |
| ML | Training | [train.md](docs/train.md) | [train.es.md](docs/train.es.md) |
| ML | Model persistence | [model_io.md](docs/model_io.md) | [model_io.es.md](docs/model_io.es.md) |
| ML | Use case: spam classifier | [spam_classifier.md](docs/spam_classifier.md) | [spam_classifier.es.md](docs/spam_classifier.es.md) |

---

<a id="roadmap"></a>

## 🧩 Roadmap

### PHOBOS Core & ML

- [X] Implement `tensor.c` (core tensor structure)
- [X] Add basic operations (MatMul, ReLU, Softmax)
- [X] Implement logistic regression
- [X] Add SGD optimizer
- [X] Build shared library `.so` for Python bindings
- [X] Bilingual API documentation (EN / ES)
- [ ] Hardening EPIC: bug fixes, input validation, `float64` support
- [ ] Split the repository into `core/`, `ml/` and `tlaloc/` modules
- [ ] CI build matrix across Linux distributions
- [ ] Create JNI wrapper for Java
- [ ] Integrate with Spark MLlib (Transformer + Estimator)
- [ ] Add benchmarks and profiling tools

### TLALOC

- [ ] Couette flow (with and without pressure gradient)
- [ ] Plane Poiseuille flow
- [ ] Stokes' first problem
- [ ] Validation of numerical results against analytical solutions
- [ ] Python bindings (ctypes) and UI

---

<a id="contributing"></a>

## 🤝 Contributing

Contributions, issues and feature requests are welcome. Feel free to open a PR
or start a discussion.

Before opening a pull request:

1. Format your changes with `make format` (the style is defined in `.clang-format`).
2. Make sure the code compiles without warnings and all tests pass.
3. CI runs the tests under Valgrind; a PR must pass CI to be merged.

---

<a id="license"></a>

## 📜 License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for
details.

---

<a id="references"></a>

## 📖 References

- Batchelor, G. K. (1967). *An introduction to fluid dynamics*. Cambridge University Press.
- Rodríguez Torres, J. A. (1990). *Mecánica de fluidos* [Undergraduate thesis, Universidad Nacional Autónoma de México].
- Shawaqfeh, A., & Albaali, G. (2018). Using computer simulation and computational fluid dynamics in analysis of temperature distribution in thermal sterilization process. In *Proceedings of the 2018 International Conference on Geoinformatics and Data Analysis* (pp. 182–185). Association for Computing Machinery.
- Stokes, G. G. (1851). On the effect of the internal friction of fluids on the motion of pendulums. *Transactions of the Cambridge Philosophical Society, 9*, 8–106.
- Weller, H. G., Tabor, G., Jasak, H., & Fureby, C. (1998). A tensorial approach to computational continuum mechanics using object-oriented techniques. *Computers in Physics, 12*(6), 620–631.
- White, F. M. (2006). *Viscous fluid flow* (3rd ed.). McGraw-Hill.

---

<a id="acknowledgements"></a>

## ⭐ Acknowledgements

This project is inspired by the internals of frameworks such as:

- PyTorch (C++ backend)
- TensorFlow (C++ core)
- ONNX Runtime
- XGBoost / LightGBM

PHOBOS aims to provide an educational yet production-oriented view of how
numerical and ML engines work under the hood.

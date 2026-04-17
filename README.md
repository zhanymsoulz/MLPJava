Multilayer Perceptron (MLP) – Java OOP Project
Overview

This project is an object-oriented implementation of a Multilayer Perceptron (MLP) neural network written in Java, developed for an Object-Oriented Programming (OOP) course.

The goal of the project is twofold:

Implement a working MLP with online backpropagation.

Apply solid OOP principles (encapsulation, polymorphism, Open–Closed Principle, generics, controlled coercion, exception handling).

The implementation supports both classification and regression tasks and is designed to be easily extensible without modifying core application logic.

Features

Fully connected Multilayer Perceptron

Online (stochastic) backpropagation

Configurable network topology

Multiple activation functions:

Sigmoid

Tanh

Linear

Softmax (vector activation, optional)

Dataset normalization (min–max scaling)

Training, testing, and prediction phases clearly separated

External experiment configuration via .properties files

Open–Closed Principle–friendly design

Clean exception handling

No external ML libraries (pure Java)

Project Structure
MLP/
├── configs/                 # Experiment configuration files
│   ├── xor.properties
│   ├── sin.properties
│   ├── mpg.properties
│   └── quake.properties
│
├── data/                    # Training / test datasets
│   ├── train_xor.dat
│   ├── train_sin.dat
│   ├── train_mpg.dat
│   └── train_quake.dat
│
├── src/main/java/
│   ├── app/                 # Application layer
│   │   ├── Main.java
│   │   ├── ExperimentConfig.java
│   │   ├── GlobalConfigurable.java
│   │   ├── ExperimentConfigLoader.java
│   │   └── ActivationFactory.java
│   │
│   ├── mlp/                 # Core MLP implementation
│   │   ├── MultilayerPerceptron.java
│   │   ├── Layer.java
│   │   ├── Neuron.java
│   │   └── activation/
│   │       ├── Activation.java
│   │       ├── Sigmoid.java
│   │       ├── Tanh.java
│   │       ├── Linear.java
│   │       └── Softmax.java
│   │
│   └── util/                # Utilities
│       ├── Dataset.java
│       ├── DataIO.java
│       ├── Scaler.java
│       ├── Datable.java
│       └── Pair.java
│
├── out/                     # Compiled .class files
│
└── README.md

Datasets

The project includes the following datasets:

XOR – binary classification (2 inputs, 1 output)

SIN – regression of a sine function

MPG – fuel efficiency regression

QUAKE – earthquake-related regression data

Dataset format:

nInputs nOutputs nPatterns
x₁ x₂ ... y
...

How to Compile

From the project root:

mkdir -p out
javac -d out src/main/java/app/*.java \
           src/main/java/mlp/*.java \
           src/main/java/mlp/activation/*.java \
           src/main/java/mlp/loss/*.java \
           src/main/java/util/*.java


This compiles all .class files into the out/ directory.

How to Run

Run from the project root:

java -cp out app.Main


or specify an experiment:

java -cp out app.Main xor
java -cp out app.Main sin
java -cp out app.Main mpg
java -cp out app.Main quake


The experiment name corresponds to a .properties file in the configs/ directory.

Configuration (Open–Closed Principle)

Each experiment is defined in an external configuration file, for example:

configs/xor.properties

name=XOR
trainPath=data/train_xor.dat
testPath=data/train_xor.dat
topology=2,2,1
hiddenActivation=tanh
outputActivation=sigmoid
eta=0.15
mu=0.9
epochs=2000
scaleInputs=false
scaleOutputs=false

Adding a new experiment requires:

Adding a dataset to data/

Adding a new .properties file to configs/

Running java -cp out app.Main <experimentName>

No modification of application code is required, satisfying the Open–Closed Principle.

Design Decisions
Activation Functions

Scalar activations (Sigmoid, Tanh, Linear) implement a common Activation interface.

Softmax is treated as a vector activation and applied at the output layer only.

Generics

Used where types are consistent and meaningful:

Generic data loaders

Generic metric interfaces

Generic utility containers (e.g. Pair<A,B>)

Generics are intentionally not used for activation return types to preserve type safety.

Coercion

Used explicitly and safely:

Upcasting concrete activations to interfaces

Controlled downcasting for vector activations

Numeric coercion for floating-point computation

String-to-type coercion for configuration parsing

Exception Handling

I/O and configuration errors are handled at the application boundary (main)

Clear error messages are printed for missing files or invalid configurations

Program exits gracefully with appropriate exit codes

Training, Testing, Prediction

Training: forward propagation + backpropagation + weight updates

Testing: forward propagation + error computation (no weight updates)

Prediction: forward propagation only (inference)

This separation reflects real-world machine learning workflows.

Educational Objectives

This project demonstrates:

Object-oriented design in Java

Separation of concerns

Polymorphism and interfaces

Open–Closed Principle

Proper use of generics

Explicit and safe coercion

Clean exception handling

Practical implementation of neural networks

Notes

The project intentionally avoids external ML libraries.

The focus is on clarity, extensibility, and correctness, not performance.

The architecture allows easy extension to new datasets, activation functions, or loss metrics.

Author

Developed as part of an Object-Oriented Programming course project.
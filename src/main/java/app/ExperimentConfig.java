// src/main/java/app/ExperimentConfig.java
package app;

import mlp.activation.Activation;
import mlp.activation.Linear;
import mlp.activation.Sigmoid;
import mlp.activation.Tanh;

public class ExperimentConfig extends GlobalConfigurable {
    public int[] topology = new int[]{2, 2, 1};           // e.g. {2, 2, 1}
    public double eta = 0.01;          // learning rate
    public double mu = 0.9;            // momentum
    public int epochs = 2000;

    // Scaling options (keep simple for now)
    public boolean scaleInputsToMinus1Plus1 = false;
    public boolean scaleOutputsToMinus1Plus1 = false; // only valid for regression w/ 1 output

    public ExperimentConfig(
            String name,
            String trainPath,
            String testPath,
            Activation hiddenActivation,
            Activation outputActivation
    ) {
        super(name, trainPath, testPath, hiddenActivation, outputActivation);
    }
    public ExperimentConfig(
            String name,
            String trainPath,
            String testPath,
            int[] topology,
            Activation hiddenActivation,
            Activation outputActivation,
            double eta,
            double mu,
            int epochs,
            boolean scaleInputsToMinus1Plus1,
            boolean scaleOutputsToMinus1Plus1
    ) {
        super(name, trainPath, testPath, hiddenActivation, outputActivation);
        this.topology = topology;
        this.eta = eta;
        this.mu = mu;
        this.epochs = epochs;
        this.scaleInputsToMinus1Plus1 = scaleInputsToMinus1Plus1;
        this.scaleOutputsToMinus1Plus1 = scaleOutputsToMinus1Plus1;
    }

    // Factory methods (predefined experiments)

    public static ExperimentConfig xor() {
        return new ExperimentConfig(
                "XOR",
                "data/train_xor.dat",
                "data/test_xor.dat",
                new int[]{2, 2, 1},
                new Tanh(),
                new Sigmoid(),
                0.15,
                0.9,
                2000,
                false,
                false
        );
    }

    public static ExperimentConfig sin() {
        return new ExperimentConfig(
                "SIN",
                "data/train_sin.dat",
                "data/test_sin.dat",
                new int[]{1, 10, 1},
                new Tanh(),
                new Linear(),
                0.01,
                0.9,
                3000,
                true,
                false
        );
    }

    public static ExperimentConfig mpg() {
        return new ExperimentConfig(
                "MPG",
                "data/train_mpg.dat",
                "data/test_mpg.dat",
                new int[]{9, 12, 1},
                new Tanh(),
                new Linear(),
                0.005,
                0.9,
                5000,
                true,
                true
        );
    }

    public static ExperimentConfig quake() {
        return new ExperimentConfig(
                "QUAKE",
                "data/train_quake.dat",
                "data/test_quake.dat",
                new int[]{3, 8, 1},
                new Tanh(),
                new Linear(),
                0.005,
                0.9,
                3000,
                false,  // your sample looks already normalized; set true if needed
                false
        );
    }
}

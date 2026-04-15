package app;

import mlp.MultilayerPerceptron;
import util.Data;
import util.Dataset;
import util.Datable;
import util.Scaler;
import util.SyntheticData;

import java.io.FileNotFoundException;
import java.io.IOException;
import java.util.Arrays;

public class Main {

    public static void main(String[] args) {
        try {
            run(args);
        } catch (FileNotFoundException e) {
            System.err.println("File not found: " + e.getMessage());
            System.err.println("Tip: run from project root so relative paths like data/ and configs/ work.");
            System.exit(2);
        } catch (IllegalArgumentException e) {
            System.err.println("Invalid configuration or data: " + e.getMessage());
            System.exit(3);
        } catch (IOException e) {
            System.err.println("I/O error: " + e.getMessage());
            System.exit(4);
        } catch (Exception e) {
            System.err.println("Unexpected error: " + e.getClass().getSimpleName() + " - " + e.getMessage());
            System.exit(1);
        }
    }

    private static void run(String[] args) throws IOException {
        Data data = new Data();
        Datable<Dataset> dataLoader = data;
        Datable<Dataset> syntheticDatasetLoader = new SyntheticData();
        Scaler scaler = data;

        ExperimentConfig cfg = pickExperiment(args);

        System.out.println("=== Running experiment: " + cfg.name + " ===");
        System.out.println("Train file: " + cfg.trainPath);
        if (cfg.testPath != null) System.out.println("Test file:  " + cfg.testPath);
        System.out.println("Topology:   " + Arrays.toString(cfg.topology));
        System.out.println("Act: hidden=" + cfg.getHiddenActivation() + ", output=" + cfg.getOutputActivation());
        System.out.println("eta=" + cfg.eta + " mu=" + cfg.mu + " epochs=" + cfg.epochs);
        System.out.println();

        Dataset train = dataLoader.readData(cfg.trainPath);
        Dataset syntheticTrain = syntheticDatasetLoader.readData(cfg.trainPath);
        Dataset test = (cfg.testPath == null) ? train : dataLoader.readData(cfg.testPath);
        syntheticDatasetLoader.printDataset(syntheticTrain, 10);

        if (cfg.scaleInputsToMinus1Plus1) {
            double[] minIn = scaler.minDatasetInputs(train);
            double[] maxIn = scaler.maxDatasetInputs(train);
            scaler.minMaxScalerDataSetInputs(train, -1.0, 1.0, minIn, maxIn);
            if (test != train) {
                scaler.minMaxScalerDataSetInputs(test, -1.0, 1.0, minIn, maxIn);
            }
        }

        if (cfg.scaleOutputsToMinus1Plus1) {
            if (train.nOfOutputs != 1) {
                throw new IllegalArgumentException("Output scaling only supports 1 output (regression).");
            }
            double minOut = scaler.minDatasetOutputs(train);
            double maxOut = scaler.maxDatasetOutputs(train);
            scaler.minMaxScalerDataSetOutputs(train, -1.0, 1.0, minOut, maxOut);
            if (test != train) {
                scaler.minMaxScalerDataSetOutputs(test, -1.0, 1.0, minOut, maxOut);
            }
        }

        MultilayerPerceptron mlp = new MultilayerPerceptron();
        mlp.setHiddenActivation(cfg.hiddenActivation);
        mlp.setOutputActivation(cfg.outputActivation);
        mlp.eta = cfg.eta;
        mlp.mu = cfg.mu;
        mlp.initialize(cfg.topology.length, cfg.topology);

        double bestTest = Double.POSITIVE_INFINITY;

        for (int epoch = 1; epoch <= cfg.epochs; epoch++) {
            mlp.trainOnline(train);

            if (epoch == 1 || epoch % 100 == 0 || epoch == cfg.epochs) {
                double mseTrain = mlp.test(train);
                double mseTest = mlp.test(test);
                bestTest = Math.min(bestTest, mseTest);

                System.out.printf("Epoch %d | MSE train=%.6f | MSE test=%.6f | best test=%.6f%n",
                        epoch, mseTrain, mseTest, bestTest);
            }
        }

        System.out.println();
        System.out.println("Predictions (first 5 patterns):");
        mlp.predict(train);
    }

    private static ExperimentConfig pickExperiment(String[] args) throws IOException {
        String key = (args == null || args.length == 0) ? "xor" : args[0].trim().toLowerCase();
        return ExperimentConfigLoader.load(key);
    }
}

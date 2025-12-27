// src/main/java/mlp/MultilayerPerceptron.java
package mlp;

import util.Dataset;

import java.io.*;
import java.util.Arrays;
import java.util.Random;

import mlp.activation.Activation;
import mlp.activation.Sigmoid;
import mlp.activation.Tanh;
import mlp.loss.RegressionLoss;
import mlp.loss.MSE;

public class MultilayerPerceptron {

    // Public hyperparameters (same as your C++)
    public double eta = 0.1;  // learning rate
    public double mu  = 0.9;  // momentum
    private int deltaCoefficient = 1; // unused for now

    // Config
    private Activation hiddenActivation = new Tanh();
    private Activation outputActivation = new Sigmoid();
    private RegressionLoss loss = new MSE();

    // Network structure
    private int nOfLayers = 0;
    private Layer[] layers = null;

    // Internal buffers
    private final Random rng = new Random(12345);

    public MultilayerPerceptron() { }

    // Optional: reproducibility
    public void setSeed(long seed) { rng.setSeed(seed); }

    public void setHiddenActivation(Activation a) { this.hiddenActivation = a; }
    public void setOutputActivation(Activation a) { this.outputActivation = a; }
    public void setLoss(RegressionLoss l) { this.loss = l; }

    public int initialize(int nl, int[] npl) {
        if (nl < 2) throw new IllegalArgumentException("Need at least 2 layers (input + output).");
        if (npl == null || npl.length != nl) throw new IllegalArgumentException("npl length must equal nl.");

        this.nOfLayers = nl;
        this.layers = new Layer[nl];

        // Input layer: neurons have no weights
        layers[0] = new Layer(npl[0], 0);

        // Hidden + output layers: each neuron has prevLayerNeurons + 1 (bias) weights
        for (int h = 1; h < nl; h++) {
            int prev = npl[h - 1];
            int cur = npl[h];
            layers[h] = new Layer(cur, prev + 1);
        }

        randomWeights();
        resetAllDeltas();
        return 0;
    }

    private void resetAllDeltas() {
        if (layers == null) return;
        for (int h = 1; h < nOfLayers; h++) {
            for (Neuron neuron : layers[h].getNeurons()) {
                neuron.delta = 0.0;
                neuron.out = 0.0;
                Arrays.fill(neuron.deltaW, 0.0);
                Arrays.fill(neuron.lastDeltaW, 0.0);
            }
        }
        for (Neuron neuron : layers[0].getNeurons()) {
            neuron.out = 0.0;
            neuron.delta = 0.0;
        }
    }

    private void randomWeights() {
        for (int h = 1; h < nOfLayers; h++) {
            for (Neuron neuron : layers[h].getNeurons()) {
                for (int i = 0; i < neuron.w.length; i++) {
                    neuron.w[i] = randomDouble(-1.0, 1.0);
                }
            }
        }
    }

    private double randomDouble(double low, double high) {
        return low + (high - low) * rng.nextDouble();
    }

    private void feedInputs(double[] input) {
        if (layers == null) throw new IllegalStateException("Network not initialized.");
        if (input.length != layers[0].getNOfNeurons()) {
            throw new IllegalArgumentException("Input size mismatch: expected " + layers[0].getNOfNeurons()
                    + " got " + input.length);
        }
        for (int i = 0; i < input.length; i++) {
            layers[0].getNeurons()[i].out = input[i];
        }
    }

    private void getOutputs(double[] output) {
        Layer outLayer = layers[nOfLayers - 1];
        if (output.length != outLayer.getNOfNeurons()) {
            throw new IllegalArgumentException("Output buffer size mismatch.");
        }
        for (int j = 0; j < outLayer.getNOfNeurons(); j++) {
            output[j] = outLayer.getNeurons()[j].out;
        }
    }

    private void copyWeights() {
        for (int h = 1; h < nOfLayers; h++) {
            for (Neuron neuron : layers[h].getNeurons()) {
                System.arraycopy(neuron.w, 0, neuron.wCopy, 0, neuron.w.length);
            }
        }
    }

    private void restoreWeights() {
        for (int h = 1; h < nOfLayers; h++) {
            for (Neuron neuron : layers[h].getNeurons()) {
                System.arraycopy(neuron.wCopy, 0, neuron.w, 0, neuron.w.length);
            }
        }
    }

    private void forwardPropagate() {
        for (int h = 1; h < nOfLayers; h++) {
            Activation act = (h == nOfLayers - 1) ? outputActivation : hiddenActivation;

            Layer prev = layers[h - 1];
            Layer cur = layers[h];

            for (Neuron neuron : cur.getNeurons()) {
                double net = 0.0;

                // weights[0..prev-1] * prevOut + biasWeight * 1
                for (int i = 0; i < prev.getNOfNeurons(); i++) {
                    net += neuron.w[i] * prev.getNeurons()[i].out;
                }
                net += neuron.w[prev.getNOfNeurons()]; // bias

                neuron.out = act.f(net);
            }
        }
    }

    private double obtainError(double[] target) {
        double[] out = new double[layers[nOfLayers - 1].getNOfNeurons()];
        getOutputs(out);
        return loss.perPattern(target, out);
    }

    private void backpropagateError(double[] target) {
        // Output layer deltas
        int outIdx = nOfLayers - 1;
        Layer outLayer = layers[outIdx];

        if (target.length != outLayer.getNOfNeurons()) {
            throw new IllegalArgumentException("Target size mismatch.");
        }

        for (int j = 0; j < outLayer.getNOfNeurons(); j++) {
            Neuron neuron = outLayer.getNeurons()[j];
            double out = neuron.out;

            // delta = (t - y) * f'(out)
            neuron.delta = (target[j] - out) * outputActivation.dfFromOut(out);
        }

        // Hidden layers deltas (from last hidden down to first hidden)
        for (int h = nOfLayers - 2; h >= 1; h--) {
            Layer cur = layers[h];
            Layer next = layers[h + 1];

            for (int j = 0; j < cur.getNOfNeurons(); j++) {
                Neuron neuron = cur.getNeurons()[j];

                double sum = 0.0;
                int count = (int) sum;
                for (Neuron nextNeuron : next.getNeurons()) {
                    // nextNeuron.w[j] connects current neuron j -> next neuron
                    sum += nextNeuron.w[j] * nextNeuron.delta;
                    count++;
                }

                double out = neuron.out;
                neuron.delta = hiddenActivation.dfFromOut(out) * sum / count;
            }
        }
    }

    private void accumulateChange() {
        // Accumulate deltaW for each neuron (layer 1..last)
        for (int h = 1; h < nOfLayers; h++) {
            Layer prev = layers[h - 1];
            Layer cur = layers[h];

            for (Neuron neuron : cur.getNeurons()) {
                // weights for inputs
                for (int i = 0; i < prev.getNOfNeurons(); i++) {
                    neuron.deltaW[i] += neuron.delta * prev.getNeurons()[i].out;
                }
                // bias
                neuron.deltaW[prev.getNOfNeurons()] += neuron.delta * deltaCoefficient;
            }
        }
    }

    private void weightAdjustment() {
        for (int h = 1; h < nOfLayers; h++) {
            Layer cur = layers[h];

            for (Neuron neuron : cur.getNeurons()) {
                for (int i = 0; i < neuron.w.length; i++) {
                    double change = eta * neuron.deltaW[i] + mu * neuron.lastDeltaW[i];
                    neuron.w[i] += change;
                    neuron.lastDeltaW[i] = change;
                    neuron.deltaW[i] = 0.0; // reset after applying

                }
            }
        }
    }

    private void printNetwork() {
        System.out.println("MLP weights:");
        for (int h = 1; h < nOfLayers; h++) {
            System.out.println("Layer " + h + " (neurons=" + layers[h].getNOfNeurons() + ")");
            int prevN = layers[h - 1].getNOfNeurons();
            for (int j = 0; j < layers[h].getNOfNeurons(); j++) {
                Neuron n = layers[h].getNeurons()[j];
                System.out.print("  Neuron " + j + " w=[");
                for (int i = 0; i < n.w.length; i++) {
                    if (i == prevN) System.out.print(" bias:");
                    System.out.print(n.w[i]);
                    if (i < n.w.length - 1) System.out.print(", ");
                }
                System.out.println(" ]");
            }
        }
    }

    private void performEpochOnline(double[] input, double[] target) {
        feedInputs(input);
        forwardPropagate();
        backpropagateError(target);
        accumulateChange();
        weightAdjustment();
    }

    // ---------- Public API (matches your C++ names) ----------

    public double test(Dataset dataset) {
        if (dataset == null) throw new IllegalArgumentException("dataset is null");
        if (layers == null) throw new IllegalStateException("Network not initialized.");
        if (dataset.nOfInputs != layers[0].getNOfNeurons()) {
            throw new IllegalArgumentException("Dataset inputs mismatch with network input layer.");
        }
        if (dataset.nOfOutputs != layers[nOfLayers - 1].getNOfNeurons()) {
            throw new IllegalArgumentException("Dataset outputs mismatch with network output layer.");
        }

        double mseSum = 0.0;
        for (int p = 0; p < dataset.nOfPatterns; p++) {
            feedInputs(dataset.inputs[p]);
            forwardPropagate();
            mseSum += obtainError(dataset.outputs[p]);
        }
        return mseSum / dataset.nOfPatterns;
    }

    // Prints predictions (you can modify to return a matrix if you prefer)
    public void predict(Dataset testDataset) {
        if (testDataset == null) throw new IllegalArgumentException("testDataset is null");
        double[] out = new double[testDataset.nOfOutputs];

        for (int p = 0; p < testDataset.nOfPatterns; p++) {
            feedInputs(testDataset.inputs[p]);
            forwardPropagate();
            getOutputs(out);

            // Simple output: pattern index + predicted outputs
            System.out.print("p=" + p + " pred=[");
            for (int i = 0; i < out.length; i++) {
                System.out.print(out[i]);
                if (i < out.length - 1) System.out.print(", ");
            }
            System.out.println("]");
        }
    }

    // One training epoch over the dataset (online SGD)
    public void trainOnline(Dataset trainDataset) {
        if (trainDataset == null) throw new IllegalArgumentException("trainDataset is null");
        for (int p = 0; p < trainDataset.nOfPatterns; p++) {
            performEpochOnline(trainDataset.inputs[p], trainDataset.outputs[p]);
        }
    }

    // errorTrain and errorTest must be length >= maxiter
    public void runOnlineBackPropagation(Dataset trainDataset, Dataset testDataset,
                                         int maxiter, double[] errorTrain, double[] errorTest) {
        if (maxiter <= 0) throw new IllegalArgumentException("maxiter must be > 0");
        if (errorTrain == null || errorTrain.length < maxiter) {
            throw new IllegalArgumentException("errorTrain must have length >= maxiter");
        }
        if (errorTest == null || errorTest.length < maxiter) {
            throw new IllegalArgumentException("errorTest must have length >= maxiter");
        }

        for (int epoch = 0; epoch < maxiter; epoch++) {
            trainOnline(trainDataset);
            errorTrain[epoch] = test(trainDataset);
            errorTest[epoch] = test(testDataset);
        }
    }

    // Optional Kaggle: Save model weights
    public boolean saveWeights(String filePath) {
        if (layers == null) throw new IllegalStateException("Network not initialized.");

        try (BufferedWriter bw = new BufferedWriter(new FileWriter(filePath))) {
            // Header: number of layers + neurons per layer
            bw.write(Integer.toString(nOfLayers));
            bw.newLine();
            for (int h = 0; h < nOfLayers; h++) {
                bw.write(Integer.toString(layers[h].getNOfNeurons()));
                if (h < nOfLayers - 1) bw.write(" ");
            }
            bw.newLine();

            // Weights: layer 1..last
            for (int h = 1; h < nOfLayers; h++) {
                for (int j = 0; j < layers[h].getNOfNeurons(); j++) {
                    Neuron neuron = layers[h].getNeurons()[j];
                    for (int i = 0; i < neuron.w.length; i++) {
                        bw.write(Double.toString(neuron.w[i]));
                        if (i < neuron.w.length - 1) bw.write(" ");
                    }
                    bw.newLine();
                }
            }
            return true;
        } catch (IOException e) {
            return false;
        }
    }

    // Optional Kaggle: Load model weights
    public boolean readWeights(String filePath) {
        try (BufferedReader br = new BufferedReader(new FileReader(filePath))) {
            String line = br.readLine();
            if (line == null) return false;
            int nl = Integer.parseInt(line.trim());

            line = br.readLine();
            if (line == null) return false;
            String[] parts = line.trim().split("\\s+");
            if (parts.length != nl) return false;

            int[] npl = new int[nl];
            for (int i = 0; i < nl; i++) npl[i] = Integer.parseInt(parts[i]);

            initialize(nl, npl);

            // Read weights for each neuron in layer 1..last
            for (int h = 1; h < nOfLayers; h++) {
                for (int j = 0; j < layers[h].getNOfNeurons(); j++) {
                    line = br.readLine();
                    if (line == null) return false;
                    String[] wStr = line.trim().split("\\s+");
                    Neuron neuron = layers[h].getNeurons()[j];
                    if (wStr.length != neuron.w.length) return false;

                    for (int i = 0; i < neuron.w.length; i++) {
                        neuron.w[i] = Double.parseDouble(wStr[i]);
                    }
                }
            }

            resetAllDeltas();
            return true;
        } catch (Exception e) {
            return false;
        }
    }

    // Extra: for debugging
    public void debugPrintNetwork() { printNetwork(); }

    // Extra: rollback-like behavior during training if you want (copy/restore)
    public void snapshotWeights() { copyWeights(); }
    public void restoreSnapshot() { restoreWeights(); }
}

// src/main/java/util/DataIO.java
package util;

import java.io.*;

public class Data implements Datable<Dataset>, Scaler {

    public Data() {}

    // Reads your .dat format:
    // first line: nInputs nOutputs nPatterns
    // then nPatterns lines with (nInputs + nOutputs) doubles
    public Dataset readData(String filePath) throws IOException {
        try (BufferedReader br = new BufferedReader(new FileReader(filePath))) {

            String header = nextNonEmptyLine(br);
            if (header == null) throw new IOException("Empty file: " + filePath);

            String[] h = header.trim().split("\\s+");
            if (h.length < 3) throw new IOException("Bad header in " + filePath);

            int nInputs = Integer.parseInt(h[0]);
            int nOutputs = Integer.parseInt(h[1]);
            int nPatterns = Integer.parseInt(h[2]);

            double[][] inputs = new double[nPatterns][nInputs];
            double[][] outputs = new double[nPatterns][nOutputs];

            int expectedCols = nInputs + nOutputs;

            int p = 0;
            String line;
            while (p < nPatterns && (line = nextNonEmptyLine(br)) != null) {
                String[] parts = line.trim().split("\\s+");
                if (parts.length != expectedCols) {
                    throw new IOException("Bad row at pattern " + p + " in " + filePath
                            + ": expected " + expectedCols + " numbers, got " + parts.length);
                }

                for (int i = 0; i < nInputs; i++) {
                    inputs[p][i] = Double.parseDouble(parts[i]);
                }
                for (int o = 0; o < nOutputs; o++) {
                    outputs[p][o] = Double.parseDouble(parts[nInputs + o]);
                }
                p++;
            }

            if (p != nPatterns) {
                throw new IOException("File ended early: expected " + nPatterns + " patterns, got " + p);
            }

            return new Dataset(nInputs, nOutputs, nPatterns, inputs, outputs);
        }
        catch (IOException e) {
            throw new IOException("Error reading data file " + filePath + ": " + e.getMessage(), e);
        }
    }

    public void printDataset(Dataset dataset, int len) {
        if (dataset == null) {
            System.out.println("Dataset = null");
            return;
        }
        int toPrint = Math.min(len, dataset.nOfPatterns);
        System.out.println("Dataset: inputs=" + dataset.nOfInputs
                + " outputs=" + dataset.nOfOutputs
                + " patterns=" + dataset.nOfPatterns);

        for (int p = 0; p < toPrint; p++) {
            System.out.print("p=" + p + " x=[");
            for (int i = 0; i < dataset.nOfInputs; i++) {
                System.out.print(dataset.inputs[p][i]);
                if (i < dataset.nOfInputs - 1) System.out.print(", ");
            }
            System.out.print("] y=[");
            for (int o = 0; o < dataset.nOfOutputs; o++) {
                System.out.print(dataset.outputs[p][o]);
                if (o < dataset.nOfOutputs - 1) System.out.print(", ");
            }
            System.out.println("]");
        }
    }

    // Equivalent to integerRandomVectoWithoutRepeating in C++
    // Returns howMany unique ints from [min, max] (inclusive), no repeats.
    public static int[] integerRandomVectorWithoutRepeating(int min, int max, int howMany) {
        if (min > max) throw new IllegalArgumentException("min > max");
        int total = max - min + 1;
        if (howMany < 0 || howMany > total) {
            throw new IllegalArgumentException("howMany must be in [0, " + total + "]");
        }

        int[] pool = new int[total];
        for (int i = 0; i < total; i++) pool[i] = min + i;

        int[] selected = new int[howMany];
        for (int i = 0; i < howMany; i++) {
            int idx = RandomUtils.randomInt(0, total - i - 1);
            selected[i] = pool[idx];
            // swap with last available
            pool[idx] = pool[total - i - 1];
        }
        return selected;
    }

    private static String nextNonEmptyLine(BufferedReader br) throws IOException {
        String line;
        while ((line = br.readLine()) != null) {
            line = line.trim();
            if (!line.isEmpty()) return line;
        }
        return null;
    }

    @Override
    public double minMaxScaler(double x,
                                      double minAllowed, double maxAllowed,
                                      double minData, double maxData) {
        if (maxData == minData) {
            // Constant feature; map to middle of allowed range
            return (minAllowed + maxAllowed) / 2.0;
        }
        return minAllowed + (x - minData) * (maxAllowed - minAllowed) / (maxData - minData);
    }
    @Override
    // Scale dataset inputs feature-wise using minData/maxData arrays (length nOfInputs)
    public void minMaxScalerDataSetInputs(Dataset dataset,
                                                double minAllowed, double maxAllowed,
                                                double[] minData, double[] maxData) {
        if (dataset == null) throw new IllegalArgumentException("dataset is null");
        if (minData == null || maxData == null) throw new IllegalArgumentException("minData/maxData is null");
        if (minData.length != dataset.nOfInputs || maxData.length != dataset.nOfInputs) {
            throw new IllegalArgumentException("minData/maxData length must be nOfInputs");
        }

        for (int p = 0; p < dataset.nOfPatterns; p++) {
            for (int i = 0; i < dataset.nOfInputs; i++) {
                dataset.inputs[p][i] = minMaxScaler(dataset.inputs[p][i], minAllowed, maxAllowed, minData[i], maxData[i]);
            }
        }
    }

    @Override
    // Scale dataset outputs (only for regression) using scalar minData/maxData
    public void minMaxScalerDataSetOutputs(Dataset dataset,
                                                 double minAllowed, double maxAllowed,
                                                 double minData, double maxData) {
        if (dataset == null) throw new IllegalArgumentException("dataset is null");
        if (dataset.nOfOutputs != 1) {
            throw new IllegalArgumentException("This scaler expects 1 output (regression). nOfOutputs=" + dataset.nOfOutputs);
        }

        for (int p = 0; p < dataset.nOfPatterns; p++) {
            dataset.outputs[p][0] = minMaxScaler(dataset.outputs[p][0], minAllowed, maxAllowed, minData, maxData);
        }
    }

    @Override
    public double[] maxDatasetInputs(Dataset dataset) {
        if (dataset == null) throw new IllegalArgumentException("dataset is null");
        double[] max = new double[dataset.nOfInputs];

        for (int i = 0; i < dataset.nOfInputs; i++) {
            max[i] = dataset.inputs[0][i];
        }
        for (int p = 1; p < dataset.nOfPatterns; p++) {
            for (int i = 0; i < dataset.nOfInputs; i++) {
                if (dataset.inputs[p][i] > max[i]) max[i] = dataset.inputs[p][i];
            }
        }
        return max;
    }

    @Override
    public double[] minDatasetInputs(Dataset dataset) {
        if (dataset == null) throw new IllegalArgumentException("dataset is null");
        double[] min = new double[dataset.nOfInputs];

        for (int i = 0; i < dataset.nOfInputs; i++) {
            min[i] = dataset.inputs[0][i];
        }
        for (int p = 1; p < dataset.nOfPatterns; p++) {
            for (int i = 0; i < dataset.nOfInputs; i++) {
                if (dataset.inputs[p][i] < min[i]) min[i] = dataset.inputs[p][i];
            }
        }
        return min;
    }

    @Override
    public double minDatasetOutputs(Dataset dataset) {
        if (dataset == null) throw new IllegalArgumentException("dataset is null");
        if (dataset.nOfOutputs != 1) {
            throw new IllegalArgumentException("Expected 1 output.");
        }
        double min = dataset.outputs[0][0];
        for (int p = 1; p < dataset.nOfPatterns; p++) {
            if (dataset.outputs[p][0] < min) min = dataset.outputs[p][0];
        }
        return min;
    }

    @Override
    public double maxDatasetOutputs(Dataset dataset) {
        if (dataset == null) throw new IllegalArgumentException("dataset is null");
        if (dataset.nOfOutputs != 1) {
            throw new IllegalArgumentException("Expected 1 output.");
        }
        double max = dataset.outputs[0][0];
        for (int p = 1; p < dataset.nOfPatterns; p++) {
            if (dataset.outputs[p][0] > max) max = dataset.outputs[p][0];
        }
        return max;
    }

    @Override
    // Convenience: normalize inputs to [-1, 1] using dataset min/max
    public void normalizeData(Dataset dataset) {
        double[] minIn = minDatasetInputs(dataset);
        double[] maxIn = maxDatasetInputs(dataset);
        minMaxScalerDataSetInputs(dataset, -1.0, 1.0, minIn, maxIn);
    }
}

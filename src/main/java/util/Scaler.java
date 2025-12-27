// src/main/java/util/Scaler.java
package util;

public final class Scaler {

    private Scaler() {}

    // Transform scalar x into [minAllowed, maxAllowed] using minData/maxData
    public static double minMaxScaler(double x,
                                      double minAllowed, double maxAllowed,
                                      double minData, double maxData) {
        if (maxData == minData) {
            // Constant feature; map to middle of allowed range
            return (minAllowed + maxAllowed) / 2.0;
        }
        return minAllowed + (x - minData) * (maxAllowed - minAllowed) / (maxData - minData);
    }

    // Scale dataset inputs feature-wise using minData/maxData arrays (length nOfInputs)
    public static void minMaxScalerDataSetInputs(Dataset dataset,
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

    // Scale dataset outputs (only for regression) using scalar minData/maxData
    public static void minMaxScalerDataSetOutputs(Dataset dataset,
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

    public static double[] maxDatasetInputs(Dataset dataset) {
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

    public static double[] minDatasetInputs(Dataset dataset) {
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

    public static double minDatasetOutputs(Dataset dataset) {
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

    public static double maxDatasetOutputs(Dataset dataset) {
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

    // Convenience: normalize inputs to [-1, 1] using dataset min/max
    public static void normalizeData(Dataset dataset) {
        double[] minIn = minDatasetInputs(dataset);
        double[] maxIn = maxDatasetInputs(dataset);
        minMaxScalerDataSetInputs(dataset, -1.0, 1.0, minIn, maxIn);
    }
}

// src/main/java/util/Scaler.java
package util;

public interface Scaler {

    double minMaxScaler(double x, double minAllowed, double maxAllowed, double minData, double maxData);

    void minMaxScalerDataSetInputs(Dataset dataset, double minAllowed, double maxAllowed, double[] minData,
            double[] maxData);

    void minMaxScalerDataSetOutputs(Dataset dataset, double minAllowed, double maxAllowed, double minData,
            double maxData);

    double[] maxDatasetInputs(Dataset dataset);

    double[] minDatasetInputs(Dataset dataset);

    double maxDatasetOutputs(Dataset dataset);

    void normalizeData(Dataset dataset);

    double minDatasetOutputs(Dataset dataset);

}

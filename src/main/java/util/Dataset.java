// src/main/java/util/Dataset.java
package util;

public final class Dataset {
    public final int nOfInputs;
    public final int nOfOutputs;
    public final int nOfPatterns;
    public final double[][] inputs;   // [pattern][input]
    public final double[][] outputs;  // [pattern][output]

    public Dataset(int nOfInputs, int nOfOutputs, int nOfPatterns,
                   double[][] inputs, double[][] outputs) {
        this.nOfInputs = nOfInputs;
        this.nOfOutputs = nOfOutputs;
        this.nOfPatterns = nOfPatterns;
        this.inputs = inputs;
        this.outputs = outputs;
    }
}

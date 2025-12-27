package mlp;

public class Neuron {
    public double out;
    public double delta;
    public final double[] w;          // includes bias weight at last index
    public final double[] deltaW;
    public final double[] lastDeltaW;
    public final double[] wCopy;

    public Neuron(int nInputsIncludingBias) {
        this.w = new double[nInputsIncludingBias];
        this.deltaW = new double[nInputsIncludingBias];
        this.lastDeltaW = new double[nInputsIncludingBias];
        this.wCopy = new double[nInputsIncludingBias];
    }
}

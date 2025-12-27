package mlp;

public class Layer {
    private final int nOfNeurons;
    private final Neuron[] neurons;

    public Layer(int nOfNeurons, int inputsPerNeuronIncludingBias) {
        this.nOfNeurons = nOfNeurons;
        this.neurons = new Neuron[nOfNeurons];
        for (int j = 0; j < nOfNeurons; j++) {
            this.neurons[j] = new Neuron(inputsPerNeuronIncludingBias);
        }
    }

    public int getNOfNeurons() {
        return nOfNeurons;
    }
    public Neuron[] getNeurons() {
        return neurons;
    }
}
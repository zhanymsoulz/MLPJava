package app;

import mlp.activation.Activation;

public abstract class GlobalConfigurable {
    public String name;
    public String trainPath;
    public String testPath;          // can be null -> reuse train as test
    public Activation hiddenActivation;
    public Activation outputActivation;

    public GlobalConfigurable(
            String name,
            String trainPath,
            String testPath,
            Activation hiddenActivation,
            Activation outputActivation
    ) {
        this.name = name;
        this.trainPath = trainPath;
        this.testPath = testPath;
        this.hiddenActivation = hiddenActivation;
        this.outputActivation = outputActivation;
    }
    public String getHiddenActivation() {
        return hiddenActivation.getClass().getSimpleName();
    }
    public String getOutputActivation() {
        return outputActivation.getClass().getSimpleName();
    }
}

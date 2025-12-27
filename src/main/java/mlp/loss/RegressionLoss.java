// src/main/java/mlp/Loss.java
package mlp.loss;

public interface RegressionLoss {
    // Mean Squared Error per pattern (averaged over outputs)
    double perPattern(double[] target, double[] output);
}

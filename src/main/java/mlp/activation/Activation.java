// src/main/java/mlp/Activation.java
package mlp.activation;

public interface Activation {

    double f(double x);

    // Derivative computed using the neuron output (avoids recomputing net)
    double dfFromOut(double out);
}

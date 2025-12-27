package mlp.activation;

public class Sigmoid implements Activation {
    @Override public double f(double x) { return 1.0 / (1.0 + Math.exp(-x)); }
    @Override public double dfFromOut(double out) { return out * (1.0 - out); }
}

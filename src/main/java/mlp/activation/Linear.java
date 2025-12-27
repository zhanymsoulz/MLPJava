package mlp.activation;

public class Linear implements Activation {
    @Override public double f(double x) { return x; }
    @Override public double dfFromOut(double out) { return 1.0; }
}

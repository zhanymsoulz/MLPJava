package mlp.activation;

public class Tanh implements Activation {
    @Override public double f(double x) { return Math.tanh(x); }
    @Override public double dfFromOut(double out) { return 1.0 - out * out; }
    
}

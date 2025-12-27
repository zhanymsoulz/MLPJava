// src/main/java/mlp/activation/ActivationFactory.java
package mlp.activation;


public final class ActivationFactory {
    private ActivationFactory() {}

    public static Activation fromString(String s) {
        String k = s.trim().toLowerCase();
        return switch (k) {
            case "sigmoid" -> new Sigmoid();
            case "tanh" -> new Tanh();
            case "linear" -> new Linear();
            default -> throw new IllegalArgumentException("Unknown activation: " + s);
        };
    }
}

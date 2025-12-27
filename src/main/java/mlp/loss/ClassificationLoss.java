package mlp.loss;

public interface ClassificationLoss {

    double classificationErrorPerPattern(double[] target, double[] output);
} 

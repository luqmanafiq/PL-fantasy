package com.pl.PL_fantasy.predictor;

import java.util.List;

public record SquadRecommendation(
        Double totalCost,
        Double predictedPoints,
        List<PredictionResult> picks
) {
}

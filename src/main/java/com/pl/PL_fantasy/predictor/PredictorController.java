package com.pl.PL_fantasy.predictor;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import java.util.List;

@RestController
@RequestMapping("/api/v1/predictor")
public class PredictorController {
    private final PredictionService predictionService;

    public PredictorController(PredictionService predictionService) {
        this.predictionService = predictionService;
    }

    @GetMapping("/players")
    public List<PredictionResult> predictPlayers(@RequestParam(defaultValue = "1") int gameweek) {
        return predictionService.predictAll(gameweek);
    }

    @GetMapping("/squad")
    public SquadRecommendation recommendSquad(
            @RequestParam(defaultValue = "100") double budget,
            @RequestParam(defaultValue = "1") int gameweek) {
        return predictionService.recommendSquad(budget, gameweek);
    }
}

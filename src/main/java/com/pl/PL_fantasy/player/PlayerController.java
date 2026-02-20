package com.pl.PL_fantasy.player;

import com.pl.PL_fantasy.bootstrap.FplBootstrapService;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import java.util.List;

@RestController
@RequestMapping("/api/v1/players")
public class PlayerController {
    private final PlayerService playerService;
    private final FplBootstrapService bootstrapService;

    public PlayerController(PlayerService playerService, FplBootstrapService bootstrapService) {
        this.playerService = playerService;
        this.bootstrapService = bootstrapService;
    }

    @GetMapping
    public List<Player> listPlayers(
            @RequestParam(required = false) String team,
            @RequestParam(required = false) String name,
            @RequestParam(required = false) String position) {
        return playerService.getPlayers(team, name, position);
    }

    @PostMapping("/refresh")
    public ResponseEntity<String> refreshFromFplApi() {
        int imported = bootstrapService.importPlayers();
        return ResponseEntity.ok("Imported " + imported + " players from FPL API");
    }
}

package com.pl.PL_fantasy.player;

import org.springframework.stereotype.Service;

import java.util.List;

@Service
public class PlayerService {
    private final PlayerRepository repository;

    public PlayerService(PlayerRepository repository) {
        this.repository = repository;
    }

    public List<Player> getPlayers(String team, String name, String position) {
        if (position != null && !position.isBlank()) {
            return repository.findByPosition(position.toUpperCase());
        }
        if (team != null && !team.isBlank()) {
            return repository.findByTeam(team);
        }
        if (name != null && !name.isBlank()) {
            return repository.findByWebNameContainingIgnoreCase(name);
        }
        return repository.findAll();
    }

    public List<Player> saveAll(List<Player> players) {
        return repository.saveAll(players);
    }
}

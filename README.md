## Premier League Fantasy Predictor

A full-stack Fantasy Premier League predictor built with:
- **Backend:** Java + Spring Boot
- **Database:** PostgreSQL
- **Cache:** Redis
- **Frontend:** Vanilla JavaScript (served by Spring Boot)

## Features
- Imports live player data from the official FPL bootstrap API.
- Stores players in PostgreSQL with key stats (form, ICT, threat, creativity, etc.).
- Predicts next gameweek points with a weighted scoring model.
- Uses Redis cache for player predictions and squad optimization responses.
- Builds a 15-player recommended squad under budget constraints.

## API
- `POST /api/v1/players/refresh` - sync latest players from FPL API.
- `GET /api/v1/players` - list/filter players.
- `GET /api/v1/predictor/players?gameweek=1` - predicted points for all players.
- `GET /api/v1/predictor/squad?budget=100&gameweek=1` - optimized 15-player squad.

## Run locally
```bash
./mvnw spring-boot:run
```

### Optional environment variables
```bash
SPRING_DATASOURCE_URL=jdbc:postgresql://localhost:5432/plfantasy
SPRING_DATASOURCE_USERNAME=postgres
SPRING_DATASOURCE_PASSWORD=postgres
SPRING_REDIS_HOST=localhost
SPRING_REDIS_PORT=6379
```

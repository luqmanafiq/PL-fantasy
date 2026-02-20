package com.pl.PL_fantasy;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.cache.annotation.EnableCaching;

@SpringBootApplication
@EnableCaching
public class PLfantasyApplication {

    public static void main(String[] args) {
        SpringApplication.run(PLfantasyApplication.class, args);
    }
}

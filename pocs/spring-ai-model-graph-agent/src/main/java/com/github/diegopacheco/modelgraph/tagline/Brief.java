package com.github.diegopacheco.modelgraph.tagline;

public record Brief(String product, String audience) {

    public Brief {
        if (product == null || product.isBlank()) throw new IllegalArgumentException("product must not be blank");
        if (audience == null || audience.isBlank()) throw new IllegalArgumentException("audience must not be blank");
    }
}

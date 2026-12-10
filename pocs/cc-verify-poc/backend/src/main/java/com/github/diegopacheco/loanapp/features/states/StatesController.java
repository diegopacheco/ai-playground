package com.github.diegopacheco.loanapp.features.states;

import java.util.List;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/states")
public class StatesController {
    @GetMapping
    public List<StateTax> list() {
        return StateTaxes.all();
    }
}

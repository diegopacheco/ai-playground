package com.github.diegopacheco.pstack.features.loans;

import java.util.List;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/loans")
public class LoansController {
    private final LoanService service;

    public LoansController(LoanService service) {
        this.service = service;
    }

    @PostMapping
    @ResponseStatus(HttpStatus.CREATED)
    public LoanView create(@RequestBody CreateLoanRequest request) {
        return service.lend(request.bookId(), request.memberId());
    }

    @PostMapping("/{id}/return")
    public LoanView giveBack(@PathVariable long id) {
        return service.giveBack(id);
    }

    @GetMapping
    public List<LoanView> list() {
        return service.all();
    }
}

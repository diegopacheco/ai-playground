package com.github.diegopacheco.loanapp.features.applications;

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
@RequestMapping("/api/applications")
public class ApplicationsController {
    private final LoanApplicationService service;

    public ApplicationsController(LoanApplicationService service) {
        this.service = service;
    }

    @PostMapping
    @ResponseStatus(HttpStatus.CREATED)
    public ApplicationView submit(@RequestBody SubmitApplicationRequest request) {
        return service.submit(request);
    }

    @GetMapping
    public List<ApplicationView> list() {
        return service.all();
    }

    @GetMapping("/{id}")
    public ApplicationView get(@PathVariable long id) {
        return service.get(id);
    }

    @PostMapping("/{id}/approve")
    public ApplicationView approve(@PathVariable long id, @RequestBody(required = false) ReviewRequest request) {
        return service.approve(id, request);
    }

    @PostMapping("/{id}/reject")
    public ApplicationView reject(@PathVariable long id, @RequestBody(required = false) ReviewRequest request) {
        return service.reject(id, request);
    }
}

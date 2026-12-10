package com.github.diegopacheco.loanapp.features.versions;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/versions")
public class VersionsController {
    private final VersionService service;

    public VersionsController(VersionService service) {
        this.service = service;
    }

    @GetMapping
    public VersionsView get() {
        return VersionsView.of(service.current());
    }

    @PutMapping("/active")
    public VersionsView switchTo(@RequestBody SwitchVersionsRequest request) {
        return VersionsView.of(service.switchTo(request.policyVersion(), request.termsVersion()));
    }
}

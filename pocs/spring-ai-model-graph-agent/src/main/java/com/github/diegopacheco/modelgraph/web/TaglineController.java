package com.github.diegopacheco.modelgraph.web;

import com.github.diegopacheco.modelgraph.tagline.Approval;
import com.github.diegopacheco.modelgraph.tagline.Brief;
import com.github.diegopacheco.modelgraph.tagline.PendingApproval;
import com.github.diegopacheco.modelgraph.tagline.Tagline;
import com.github.diegopacheco.modelgraph.tagline.TaglineService;

import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/taglines")
public class TaglineController {

    private final TaglineService service;

    public TaglineController(TaglineService service) {
        this.service = service;
    }

    @PostMapping
    public PendingApproval draft(@RequestBody Brief brief) {
        return service.draft(brief);
    }

    @PostMapping("/{sessionId}/{runId}/decision")
    public Tagline decide(@PathVariable String sessionId, @PathVariable String runId, @RequestBody Approval approval) {
        return service.decide(sessionId, runId, approval);
    }
}

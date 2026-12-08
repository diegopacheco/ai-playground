package com.github.diegopacheco.pstack.features.members;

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
@RequestMapping("/api/members")
public class MembersController {
    private final MemberDirectory directory;

    public MembersController(MemberDirectory directory) {
        this.directory = directory;
    }

    @PostMapping
    @ResponseStatus(HttpStatus.CREATED)
    public MemberView create(@RequestBody CreateMemberRequest request) {
        return directory.join(request.toNewMember());
    }

    @GetMapping
    public List<MemberView> list() {
        return directory.all();
    }

    @GetMapping("/{id}")
    public MemberView get(@PathVariable long id) {
        return directory.get(id);
    }
}

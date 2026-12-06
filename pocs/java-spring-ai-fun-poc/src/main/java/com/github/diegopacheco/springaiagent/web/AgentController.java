package com.github.diegopacheco.springaiagent.web;

import com.github.diegopacheco.springaiagent.chat.ChatAgentService;
import com.github.diegopacheco.springaiagent.haiku.AwaitingApproval;
import com.github.diegopacheco.springaiagent.haiku.HaikuService;
import com.github.diegopacheco.springaiagent.haiku.Review;
import com.github.diegopacheco.springaiagent.rebook.Rebooking;
import com.github.diegopacheco.springaiagent.rebook.RebookingService;

import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api")
public class AgentController {

    private final ChatAgentService chat;
    private final RebookingService rebooking;
    private final HaikuService haiku;

    public AgentController(ChatAgentService chat, RebookingService rebooking, HaikuService haiku) {
        this.chat = chat;
        this.rebooking = rebooking;
        this.haiku = haiku;
    }

    @PostMapping("/chat")
    public ChatReply chat(@RequestBody MessageRequest request) {
        return new ChatReply(chat.ask(request.message()));
    }

    @PostMapping("/rebook")
    public Rebooking rebook(@RequestBody MessageRequest request) {
        return rebooking.rebook(request.message());
    }

    @PostMapping("/haiku")
    public AwaitingApproval draftHaiku(@RequestBody TopicRequest request) {
        return haiku.draft(request.topic());
    }

    @PostMapping("/haiku/{sessionId}/{runId}/review")
    public Review reviewHaiku(@PathVariable String sessionId, @PathVariable String runId, @RequestBody Review review) {
        return haiku.review(sessionId, runId, review);
    }
}

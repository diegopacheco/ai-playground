import { useMutation } from "@tanstack/react-query";
import { logger } from "../../shared/logger";
import { simulationApi } from "./api";
import type { SimInput } from "./types";

export function useSimulate() {
  return useMutation({
    mutationFn: (input: SimInput) => simulationApi.run(input),
    onSuccess: (sim) => logger.info("simulation ran", { steps: sim.steps, ms: sim.ms }),
  });
}

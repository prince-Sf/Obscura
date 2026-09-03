import type { InferenceBackend } from "../shared/types";

export interface WebGpuProbeRuntime {
  navigator?: {
    gpu?: {
      requestAdapter?: () => Promise<unknown>;
    };
  };
}

/** Pure backend policy used by the worker and unit tests. */
export function chooseInferenceBackend(webgpuAvailable: boolean): InferenceBackend {
  return webgpuAvailable ? "webgpu" : "wasm";
}

/** Feature-detect a usable adapter; absence/failure intentionally falls back to WASM. */
export async function detectInferenceBackend(
  runtime: WebGpuProbeRuntime = globalThis as unknown as WebGpuProbeRuntime,
): Promise<InferenceBackend> {
  const requestAdapter = runtime.navigator?.gpu?.requestAdapter;
  if (!requestAdapter) return "wasm";

  try {
    return chooseInferenceBackend(Boolean(await requestAdapter.call(runtime.navigator?.gpu)));
  } catch {
    return "wasm";
  }
}

declare module "onnxruntime-web/webgpu" {
  export interface TensorLike {
    data: Float32Array;
    dims: number[];
  }

  export class Tensor implements TensorLike {
    constructor(type: "float32", data: Float32Array, dims: number[]);
    data: Float32Array;
    dims: number[];
  }

  export interface InferenceSessionLike {
    inputNames: string[];
    outputNames: string[];
    run(inputs: Record<string, TensorLike>): Promise<Record<string, TensorLike>>;
  }

  export const InferenceSession: {
    create(
      modelPath: string,
      options?: { executionProviders?: string[] },
    ): Promise<InferenceSessionLike>;
  };

  export const env: {
    wasm?: {
      wasmPaths?: string | { mjs?: string; wasm?: string };
      proxy?: boolean;
    };
  };
}

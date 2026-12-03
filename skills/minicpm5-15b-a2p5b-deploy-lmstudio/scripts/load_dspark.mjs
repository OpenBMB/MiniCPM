import { pathToFileURL } from 'node:url';
const { LMStudioClient } = await import(process.env.LMSTUDIO_SDK_PATH ? pathToFileURL(process.env.LMSTUDIO_SDK_PATH).href : '@lmstudio/sdk');
const client = new LMStudioClient({baseUrl:'ws://127.0.0.1:1234'});
const draft = process.env.DSPARK_GGUF;
if (!draft) throw new Error('Set DSPARK_GGUF to an absolute local path');
const config = {
  contextLength:Number(process.env.CONTEXT_LENGTH || 4096), maxParallelPredictions:1, gpu:{ratio:1},
  llamaCppArgumentsOverride:{enabled:true, disabledParameters:[], excludeAllConfig:false,
    overrideParameters:[
      {key:'--spec-type',value:'draft-dspark'},
      {key:'--spec-draft-model',value:draft},
      {key:'--spec-draft-n-max',value:process.env.DRAFT_N_MAX || '2'},
      {key:'--spec-draft-p-min',value:'0'},
      {key:'--spec-draft-ngl',value:'99'}
    ]}
};
const modelKey=process.env.MODEL_KEY || 'minicpm5-15b-a2.5b';
const identifier=process.env.MODEL_ID || 'minicpm5-dspark';
console.log(JSON.stringify({modelKey,identifier,config},null,2));
const model=await client.llm.load(modelKey,{identifier,config});
console.log(JSON.stringify(await model.getModelInfo()));

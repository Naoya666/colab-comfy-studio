import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { transform } from 'esbuild';
const {code}=await transform(readFileSync('src/components/workflow-graph-preview-data.ts','utf8'),{loader:'ts',format:'esm'});
const {normalisePreviewGraph}=await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));
test('API graph preserves linked nodes without executing content',()=>{
 const data={'1':{class_type:'Loader',inputs:{name:'<script>unsafe</script>'}},'2':{class_type:'Sampler',inputs:{model:['1',0]}}};
 const before=JSON.stringify(data);const graph=normalisePreviewGraph(data);
 assert.equal(graph.nodes.length,2);assert.equal(graph.edges.length,1);
 assert.equal(graph.edges[0].source,'1');assert.equal(graph.edges[0].target,'2');
 assert.ok(graph.nodes.every(n=>Number.isFinite(n.x)&&Number.isFinite(n.y)));
 assert.equal(JSON.stringify(data),before);
});
test('cyclic graph has finite layout',()=>{
 const graph=normalisePreviewGraph({'1':{class_type:'A',inputs:{x:['2',0]}},'2':{class_type:'B',inputs:{x:['1',0]}}});
 assert.equal(graph.nodes.length,2);assert.ok(Number.isFinite(graph.width));assert.ok(Number.isFinite(graph.height));
});
test('UI graph with negative node coordinates shifts into visible viewBox',()=>{
 const graph=normalisePreviewGraph({
  nodes:[
   {id:1,type:'Loader',pos:[-420,-310]},
   {id:2,type:'Sampler',pos:[120,80]},
  ],
  links:[[1,1,0,2,0,'MODEL']],
 },'ui');
 assert.equal(graph.nodes.length,2);
 assert.ok(graph.nodes.every(n=>n.x>=40&&n.y>=40));
 assert.ok(graph.nodes.every(n=>n.x+n.width<=graph.width&&n.y+n.height<=graph.height));
});
test('WorkflowGraphPreview uses unified scrolling and prevents text overflow or clipping',()=>{
 const tsx=readFileSync('src/components/WorkflowGraphPreview.tsx','utf8');
 const css=readFileSync('src/components/WorkflowGraphPreview.module.css','utf8');
 assert.match(tsx,/className=\{styles\.scrollBody\}/);
 assert.match(css,/\.scrollBody\s*\{[^}]*overflow-y:\s*auto/);
 assert.match(css,/\.detailGrid\s*\{[^}]*align-items:\s*start[^}]*overflow:\s*visible/);
 assert.match(css,/\.modelList\s+strong\s*\{[^}]*overflow-wrap:\s*anywhere/);
});
test('WorkflowInspectModal preserves foldRow height, shows preview hero, and uses fixed workflow/prompt download names',()=>{
 const tsx=readFileSync('src/components/WorkflowInspectModal.tsx','utf8');
 const css=readFileSync('src/components/WorkflowInspectModal.module.css','utf8');
 const ws=readFileSync('src/components/WorkflowImportWorkspace.tsx','utf8');
 assert.match(css,/\.body\s*>\s*\*\s*\{[^}]*flex-shrink:\s*0/);
 assert.match(css,/\.foldRow\s*\{[^}]*flex:\s*none/);
 assert.match(tsx,/downloadJsonFile\(extracted\.workflow,\s*'workflow\.json'\)/);
 assert.match(tsx,/downloadJsonFile\(extracted\.prompt,\s*'prompt\.json'\)/);
 assert.match(tsx,/styles\.heroThumbButton/);
 assert.match(ws,/remoteThumbUrl:\s*fetched\.preview_data_url/);
});
test('WorkflowDependencyInspector pendingInspect handoff does not cancel itself on consumption',()=>{
 const tsx=readFileSync('src/components/WorkflowDependencyInspector.tsx','utf8');
 assert.match(tsx,/inspectSeqRef/);
 assert.match(tsx,/consumedHandoffRef/);
 assert.doesNotMatch(tsx,/onConsumeRef\.current\?\.\(\);[\s\S]*?let cancelled = false/);
});

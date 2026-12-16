// Smoke test the standalone map's JavaScript against a minimal DOM fixture.
// Run with Node.js and pass the path of the generated HTML file.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const html = fs.readFileSync(process.argv[2], "utf8");
const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)];
assert.equal(scripts.length,2);
const data = JSON.parse(scripts[0][1]);
assert.equal(data.categories.length,10);
assert.equal(data.phases.length,6);
const binary = Buffer.from(data.encoded,"base64");
assert.equal(binary.length,10*6*40*256*2);

function element() {
    return {
        children:[],selectedIndex:0,style:{},clientHeight:400,clientWidth:1024,
        add(child){this.children.push(child)},
        append(child){this.children.push(child)},
        replaceChildren(){this.children=[]}
    };
}
const elements = Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],element()]));
elements.dataset.textContent=scripts[0][1];
elements.expert.max=255;
elements.layer.max=39;
const noop=()=>{};
elements.heat.getContext=()=>({
    fillRect:noop, putImageData:noop, getImageData:noop, beginPath:noop, arc:noop, stroke:noop
});
elements.heat.getBoundingClientRect=()=>({top:0,left:0,width:1024,height:400});
const context = vm.createContext({
    atob: s=>Buffer.from(s,"base64").toString("latin1"),
    document:{getElementById:id=>elements[id],createElement:element},
    Option: function(label,value){return {label,value}},
    window:{addEventListener:noop}
});
vm.runInContext(scripts[1][1],context);
const evaluate = text => vm.runInContext(text,context);
assert.equal(elements.cat.children.length,10);
assert.equal(elements.phase.children.length,6);
assert.equal(elements.bars.children.length,10);
assert.equal(elements.top.children.length,16);
elements.layer.value="39";
elements.expert.value="255";
elements.layer.onchange();
assert.equal(evaluate("selected"),10239);
elements.heat.onkeydown({key:"ArrowUp",preventDefault:noop});
assert.equal(evaluate("selected"),9983);
elements.heat.onclick({clientX:2,clientY:2});
assert.equal(evaluate("selected"),0);
elements.top.children[0].onclick();
assert.equal(evaluate("scores[selected]"),evaluate("Math.max(...scores)"));
elements.bars.children[3].onclick();
assert.equal(evaluate("category"),3);
elements.mode.selectedIndex=1;
elements.mode.onchange();
assert.equal(evaluate("contrast"),true);
for(let phase=0;phase<6;phase++){
    elements.phase.selectedIndex=phase;
    elements.phase.onchange();
    assert.equal(evaluate("phase"),phase);
    for (const id of [0,130,2047,10239]){
        const values=data.categories.map((_,c)=>binary.readUInt16LE(2*((phase*10+c)*10240+id)));
        const n=data.categories.map(c=>data.reach[data.phases[phase]][c].families);
        const peers=n.reduce((s,x,c)=>s+(c===3?0:x),0);
        const score=evaluate("scores["+id+"]");
        if(!n[3]||!peers)assert.equal(score,null);
        else assert.ok(Math.abs(score-(values[3]-values.reduce((s,x,c)=>s+(c===3?0:x*n[c]),0)/peers)/100)<1e-8);
    }
}
console.log("Map script, category, phase, contrast, ranking and navigation OK");

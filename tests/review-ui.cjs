// Run against an isolated local DB with the standard seed. Saves one real post.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const base = process.env.TEST_BOARD_URL;
if (!base || new URL(base).hostname !== "127.0.0.1") throw Error("Set TEST_BOARD_URL to the isolated local board");
const dir = "logs/review-ui";
fs.mkdirSync(dir, {recursive:true});
const draft = "프로세스와 스레드 차이를 공부했는데 문맥 교환 비용이 아직 헷갈립니다.\n이 질문을 게시판에 올려도 될까요?";

async function run() {
  const browser = await chromium.launch({channel:"chrome", headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1280,height:960}});
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    await page.goto(base);
    await page.locator(".post-title").first().waitFor();
    const before = await page.locator(".post-title").count();
    await page.click("#open-compose");
    await page.fill("#compose-form [name=author]", "통합테스트");
    await page.fill("#compose-form [name=body]", draft);
    await page.locator("#compose-dialog").screenshot({path:dir+"/01-draft.png"});
    const [res] = await Promise.all([
      page.waitForResponse(r=>r.url().endsWith("/api/agent/review"),{timeout:300000}),
      page.click("#review-button")
    ]);
    const result = await res.json();
    fs.writeFileSync(dir+"/review.json", JSON.stringify(result,null,2));
    console.log(res.status(),JSON.stringify(result));
    assert.equal(res.status(),200);
    await page.locator("#review-content").waitFor();
    await page.setViewportSize({width:1280,height:2200});
    await page.locator("#review").screenshot({path:dir+"/02-review.png"});
    const steps = result.steps.filter(s=>s.status==="ok");
    const lookup = steps.findIndex(s=>["search_posts","detect_duplicate"].includes(s.tool));
    assert(lookup>=0);
    assert(steps.some((s,i)=>i>lookup && s.tool==="get_post_comments" && result.related_posts.some(p=>p.id===s.args.post_id)));
    assert(result.duplicate_reason && result.recommendation.reason && result.tags.length && result.improved_titles.length);
    assert(["new_post","comment"].includes(result.recommendation.action));
    for(const id of ["level","duplicate","recommendation","related","titles","tags","summary"]) {
      const el=page.locator("#review-"+id);
      assert(await el.isVisible() && (await el.innerText()).trim());
    }
    for(const tool of result.tools_used) assert((await page.innerText("#review-summary")).includes(tool));
    const related = page.locator("#review-related a").first();
    const [tab] = await Promise.all([page.waitForEvent("popup"),related.click()]);
    await tab.locator("#detail-content").waitFor();
    assert.equal(await tab.innerText("#detail-heading"),result.related_posts[0].title);
    await tab.close();
    await page.locator("#review-titles button").first().click();
    for(const b of await page.locator("#review-tags button").all()) await b.click();
    const title = await page.inputValue("#compose-form [name=title]");
    assert.equal(title,result.improved_titles[0]);
    assert.equal((await (await page.request.get(base+"/api/posts/list")).json()).length,before);
    await page.locator("#compose-dialog").screenshot({path:dir+"/03-applied.png"});
    await page.setViewportSize({width:1280,height:960});
    const [save] = await Promise.all([
      page.waitForResponse(r=>r.url().endsWith("/api/posts/") && r.request().method()==="POST"),
      page.click("#compose-form [type=submit]")
    ]);
    assert(save.ok());
    const {id} = await save.json();
    await page.reload();
    await page.locator(".post-card").filter({hasText:"통합테스트"}).filter({hasText:title}).last().locator(".post-title").click();
    await page.locator("#detail-content").waitFor();
    assert.equal(await page.innerText("#detail-heading"),title);
    assert.equal(await page.textContent("#detail-body"),draft);
    assert.deepEqual((await page.locator("#detail-tags .tag-chip").allTextContents()).sort(),result.tags.map(t=>"#"+t).sort());
    assert.equal(await page.locator(".post-title").count(),before+1);
    assert.deepEqual(errors,[]);
    await page.locator("#detail-dialog").screenshot({path:dir+"/04-saved.png"});
    console.log("PASS",before,"->",before+1,"saved id",id);
  } finally {await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});

/**
 * Google Apps Script receiver for the listening study.
 * 1. Create a new Google Sheet (owned by the researcher).
 * 2. Extensions > Apps Script, paste this file, save.
 * 3. Deploy > New deployment > type "Web app": Execute as = Me, Who has access = Anyone.
 * 4. Copy the web-app URL into site/config.js (ENDPOINT).
 * Each submission becomes one row: server time, participant id, group, full JSON.
 */
function doPost(e) {
  var lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    var body = e.postData.contents;
    var d = JSON.parse(body);
    if (d.study !== "tahc-listening-v1") throw new Error("wrong study id");
    var sh = SpreadsheetApp.getActiveSpreadsheet().getSheets()[0];
    sh.appendRow([new Date(), String(d.pid).slice(0, 32), d.group, body]);
    return ContentService.createTextOutput("ok");
  } finally {
    lock.releaseLock();
  }
}

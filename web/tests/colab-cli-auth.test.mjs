import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const read = (rel) => readFileSync(join(webRoot, rel), 'utf8');

test('AccountDirectory uses compact cards with overflow menu, config modal, official REST channel, and safe local-only unlink defaults', () => {
  const accounts = read('src/components/AccountDirectory.tsx');
  assert.match(accounts, /Colab CLI 授权/);
  assert.match(accounts, /ColabCliAuthDialog/);
  assert.doesNotMatch(accounts, /onWebOAuthFallback=/);
  assert.doesNotMatch(accounts, /Web OAuth 授权/);
  assert.match(accounts, /官方 REST API/);
  assert.match(accounts, /confirm_project_scope_revoke/);
  assert.match(accounts, /accountMenu/);
  assert.match(accounts, /配置策略与存储/);
  assert.match(accounts, /configSheet/);
  assert.match(accounts, /setDisconnectRevokeRemote\(colabChannel\(account\) !== 'colab_cli'\)/);
  assert.match(accounts, /setDeleteRevokeRemote\(colabChannel\(account\) !== 'colab_cli'\)/);
  assert.match(accounts, /同时向 Google 远端吊销令牌/);
});

test('ColabCliAuthDialog guides copy-paste authorization, JSON import fallback, Drive binding, and removes experimental Web OAuth fallback', () => {
  const dialog = read('src/components/ColabCliAuthDialog.tsx');
  assert.match(dialog, /studio-colab-cli-auth:/);
  assert.match(dialog, /复制授权链接/);
  assert.match(dialog, /新窗口打开/);
  assert.match(dialog, /提交授权码并连接/);
  assert.match(dialog, /已有现成 Colab CLI 凭据 JSON 或 Refresh Token？直接导入/);
  assert.doesNotMatch(dialog, /其他方式：使用自建 Web OAuth 授权 Colab（实验性）/);
  assert.doesNotMatch(dialog, /onWebOAuthFallback/);
  assert.match(dialog, /立即绑定 Drive/);
  assert.match(dialog, /Colab 最小必要权限/);
});

test('SettingsPage and GoogleOAuthSetup clarify shared Drive and official REST API Web OAuth configuration', () => {
  const settings = read('src/pages/SettingsPage.tsx');
  const setup = read('src/components/GoogleOAuthSetup.tsx');
  assert.match(settings, /Drive 存储与官方 REST API 抢卡通道共用/);
  assert.match(settings, /onStatusChange=\{setOauthConfigured\}/);
  assert.match(setup, /Drive 存储与官方 REST API 抢卡通道共用/);
  assert.match(setup, /Colaboratory API/);
  assert.doesNotMatch(setup, /实验性/);
  assert.match(setup, /apis\/library\/drive\.googleapis\.com/);
  assert.match(setup, /apis\/library\/colaboratory\.googleapis\.com/);
  assert.match(setup, /auth\/audience/);
  assert.match(setup, /auth\/scopes/);
  assert.match(setup, /auth\/clients\/create/);
  assert.match(setup, /data-testid="google-client-file"/);
  assert.match(setup, /已获授权的 JavaScript 来源/);
  assert.match(setup, /aria-label=\{includeAriaOnCallback \? 'Google OAuth 回调地址'/);
  assert.match(setup, /重定向 URI 已包含当前回调地址/);
  assert.match(setup, /常见报错与排查速查/);
});

test('AccountDirectory uses GoogleWebOAuthDialog with copyable raw auth URL and manual callback fallback', () => {
  const accounts = read('src/components/AccountDirectory.tsx');
  const dialog = read('src/components/GoogleWebOAuthDialog.tsx');
  assert.match(accounts, /GoogleWebOAuthDialog/);
  assert.doesNotMatch(accounts, /window\.location\.assign/);
  assert.match(dialog, /studio-google-web-oauth:/);
  assert.match(dialog, /复制授权链接/);
  assert.match(dialog, /新窗口打开/);
  assert.match(dialog, /刷新授权状态/);
  assert.match(dialog, /粘贴跳转后的回调链接手动完成/);
  assert.match(dialog, /提交回调链接并连接/);
});

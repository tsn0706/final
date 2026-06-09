/**
 * Future AI entry point.
 *
 * Today both playable AI cards still use the built-in BotController, but this
 * keeps profile-specific wiring out of main.js / MatchController so Cold Clear,
 * backend API bots, or RL policies can be plugged in later without reshaping the
 * game loop.
 */
export function configureBotForProfile(bot, profile, settings) {
  if (!bot) return;
  bot.profileId = profile?.id || 'builtin-basic';
  bot.profileKind = profile?.botKind || 'builtin-basic';
  bot.pps = settings.aiPps;
  bot.acc = 0;
  bot.enabled = bot.enabled !== false;
}

// ES module bridge re-exporting the centralized capability icon definitions from capability_icons.js.
import "./capability_icons.js";

export const {
  STATUS_COLOR,
  LUCIDE_ICONS,
  statusColor,
  iconNameFor,
  createAbilityIcon,
  createIconBadge,
} = globalThis.SkillForgeIcons;
